/////////////////////////////////////////////////////////////////////////////////////////////
//
// Implements the main RBF interpolator, coefficient management, and solver orchestration logic.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use crate::{
    common,
    config::{Params, Solvers},
    domain::Domain,
    global_trend::{GlobalTrend, GlobalTrendTransform},
    interpolant_config::{FittingAccuracyType, InterpolantSettings},
    isosurfacing::{self, Mesh},
    iterative_solvers, polynomials,
    preconditioning::{domain_decomposition::DDMTree, schwarz},
    progress::{ProgressMsg, ProgressSink, ProgressSinkExt},
};

use faer::{Mat, MatRef, Row, concat, mat::AsMatRef};
use ferreus_bbfmm::{EvaluationTargets, FmmError, TargetGrid};
use ferreus_rbf_utils::{self, FmmTree, KernelParams};
use ferreus_rmt::{BoundaryClosure, ClusterMethod};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::HashSet,
    error::Error,
    f64,
    fmt::{self, Debug},
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};

/// Coefficients of a solved RBF system.
///
/// After fitting, an RBF interpolator produces a set of coefficients
/// that define the contribution of each basis function. These
/// coefficients are stored in this struct and used during evaluation.
#[derive(Debug, Serialize, Deserialize)]
pub struct Coefficients {
    #[serde(with = "crate::serde_faer_mat")]
    /// Coefficients associated with the RBF centers (data points).
    pub point_coefficients: Mat<f64>,

    #[serde(with = "crate::serde_faer_mat::option")]
    /// Coefficients associated with the polynomial drift term, if present.
    ///
    /// This is `None` when no polynomial component was included in the
    /// system, or `Some(matrix)` otherwise.
    pub poly_coefficients: Option<Mat<f64>>,
}

impl Coefficients {
    /// Creates a new [`Coefficients`] instance from the given RBF and
    /// optional polynomial coefficients.
    pub(crate) fn new(point_coefficients: Mat<f64>, poly_coefficients: Option<Mat<f64>>) -> Self {
        Self {
            point_coefficients,
            poly_coefficients,
        }
    }
}

/// Internal helper that bundles together the data structures and routines
/// required for iterative solution of the RBF system.
///
/// This struct is not part of the public API. It exists to provide:
/// - Access to the FMM tree for fast matrix-vector products (`matvec`).
/// - Access to the DDM tree for Schwarz preconditioning (`precon`).
/// - Optional storage for monomial and orthonormal polynomial matrices
///   used when a polynomial drift term is included.
/// - A reference to the kernel settings that control evaluation.
///
/// Both `fmm_tree` and `ddm_tree` are wrapped in a `Mutex` since they may
/// be mutated during iterative solves, while `interpolant_settings` is shared
/// via `Arc` for cheap cloning and consistency.
struct IterativeSolver {
    /// Fast multipole method tree used for efficient matrix-vector products.
    pub fmm_tree: Mutex<FmmTree>,

    /// Domain decomposition tree used for Schwarz preconditioning.
    pub ddm_tree: Mutex<DDMTree>,

    /// Optional monomial basis matrix, present if a polynomial drift is included.
    pub monomial_matrix: Option<Mat<f64>>,

    /// Optional orthonormalized polynomial basis, used in preconditioning.
    pub orthonormal_poly: Option<Mat<f64>>,

    /// Kernel configuration shared across the solver.
    pub interpolant_settings: Arc<InterpolantSettings>,
}

impl IterativeSolver {
    /// Performs a full matrix-vector product with the RBF system matrix
    /// using the fast multipole method.
    pub fn matvec(&self, weights: MatRef<f64>) -> Mat<f64> {
        let mut fmm = self.fmm_tree.lock().unwrap();
        fast_matrix_vector_product(
            &mut *fmm,
            weights,
            &self.interpolant_settings.basis_size,
            None,
            &self.monomial_matrix,
            &self.interpolant_settings.nugget,
        )
    }

    /// Performs a (possibly restricted) matrix-vector product, applying
    /// only to a subset of target indices when provided.
    pub fn matvec_partial(
        &self,
        weights: MatRef<f64>,
        target_indices: Option<&Vec<usize>>,
    ) -> Mat<f64> {
        let mut fmm = self.fmm_tree.lock().unwrap();
        fast_matrix_vector_product(
            &mut *fmm,
            weights,
            &self.interpolant_settings.basis_size,
            target_indices,
            &self.monomial_matrix,
            &self.interpolant_settings.nugget,
        )
    }

    /// Applies the Schwarz preconditioner to the given residual vector.
    ///
    /// This uses the DDM tree and optional polynomial basis to compute
    /// a preconditioned residual that accelerates convergence of the
    /// iterative solver.
    pub fn precon(&self, residuals: MatRef<f64>) -> Mat<f64> {
        let matvec = |weights: MatRef<f64>, target_indices: Option<&Vec<usize>>| {
            self.matvec_partial(weights, target_indices)
        };

        schwarz::schwarz_preconditioner(
            residuals,
            &mut *self.ddm_tree.lock().unwrap(),
            &matvec,
            &self.interpolant_settings,
            &self.orthonormal_poly,
        )
    }
}

/// Helper for handling FmmError's during evaluation.
#[inline(always)]
fn panic_on_fmm_error<T>(err: FmmError) -> T {
    match err {
        FmmError::PointOutsideTree { point_index } => {
            panic!("target row {} is outside evaluator extents", point_index)
        }
        FmmError::KernelDoesNotSupportGradients => {
            panic!("gradient evaluation requested but kernel does not support gradients")
        }
        FmmError::InvalidTargets(reason) => {
            panic!("invalid evaluation targets: {reason}")
        }
    }
}

/// Enum defining whether the FMM should do a full evaluation (downward pass + leaf evaluation)
/// or a leaf only evaluation.
#[derive(Clone, Copy)]
enum FmmEvaluatorMode {
    Full,
    Leaves,
}

/// Cached kernel evaluator. Direct evaluation has no spatial extent restriction.
#[derive(Debug)]
enum Evaluator {
    Direct {
        source_points: Arc<Mat<f64>>,
        kernel_params: KernelParams,
        batch_size: usize,
    },
    Fmm(Box<FmmTree>),
}

/// Convenience helper struct used in the _evaluate function.
struct EvaluatorParams<'a> {
    evaluator: &'a mut Evaluator,
    target_points: EvaluationTargets<'a>,
    coefficients: &'a Coefficients,
    interpolant_settings: &'a InterpolantSettings,
    translation_factor: &'a [f64],
    scale_factor: &'a [f64],
    evaluate_gradients: bool,
    add_nugget: bool,
    global_trend: &'a Option<GlobalTrendTransform>,
    evaluator_mode: FmmEvaluatorMode,
}

/// Convenience builder for constructing an [`RBFInterpolator`].
///
/// This builder provides an ergonomic way to configure and create an
/// interpolator instance from input data, kernel settings, and optional
/// parameters. Supplies sensible defaults and allows incremental configuration.
///
/// The builder should be called via the [`RBFInterpolator::builder`] method.
///
/// See [`RBFInterpolator`] for details on each field.
pub struct RBFInterpolatorBuilder {
    points: Mat<f64>,
    point_values: Mat<f64>,
    interpolant_settings: InterpolantSettings,
    params: Params,
    global_trend: Option<GlobalTrend>,
    progress_callback: Option<Arc<dyn ProgressSink>>,
}

impl RBFInterpolatorBuilder {
    /// Creates a new builder with the required inputs:
    /// - `points`: coordinates of the data points.
    /// - `point_values`: corresponding scalar values at each point.
    /// - `interpolant_settings`: configuration of the RBF kernel.
    ///
    /// Default [`Params`] will be created automatically for the given kernel type.
    fn new(
        points: Mat<f64>,
        point_values: Mat<f64>,
        interpolant_settings: InterpolantSettings,
    ) -> Self {
        Self {
            points: points,
            point_values: point_values,
            interpolant_settings: interpolant_settings,
            params: Params::builder(interpolant_settings.kernel_type).build(),
            global_trend: None,
            progress_callback: None,
        }
    }

    /// Sets custom solver and algorithm parameters.
    pub fn params(mut self, params: Params) -> Self {
        self.params = params;
        self
    }

    /// Attaches a [`GlobalTrend`] transform to the interpolator.
    ///
    /// A global trend applies a geometric transform (e.g. anisotropy/scaling/rotation)
    /// to the input space before solving and evaluating.
    pub fn global_trend(mut self, global_trend: GlobalTrend) -> Self {
        self.global_trend = Some(global_trend);
        self
    }

    /// Optional callback for reporting solver progress.
    ///
    /// Skipped during serialization.
    pub fn progress_callback(mut self, progress_callback: Arc<dyn ProgressSink>) -> Self {
        self.progress_callback = Some(progress_callback);
        self
    }

    /// Builds and returns the configured [`RBFInterpolator`].
    pub fn build(self) -> RBFInterpolator {
        RBFInterpolator::new(
            self.points,
            self.point_values,
            self.interpolant_settings,
            self.global_trend,
            self.params,
            self.progress_callback,
        )
    }
}

#[doc = include_str!("../docs/rbf_interpolator.md")]
#[derive(Serialize, Deserialize, Debug)]
pub struct RBFInterpolator {
    #[serde(with = "crate::serde_faer_mat::arc")]
    /// Coordinates of the input data points.
    pub points: Arc<Mat<f64>>,

    #[serde(with = "crate::serde_faer_mat")]
    /// Scalar values at each input point.
    pub point_values: Mat<f64>,

    /// Solved coefficients for the RBF and polynomial terms.
    pub coefficients: Coefficients,

    /// Kernel settings used to configure the interpolator.
    interpolant_settings: Arc<InterpolantSettings>,

    /// Per-dimension translation factor (used for scaling/normalization for the monomial matrix).
    translation_factor: Vec<f64>,

    /// Per-dimension scaling factor (used for scaling/normalization for the monomial matrix).
    scale_factor: Vec<f64>,

    /// Solver and algorithm parameters.
    pub params: Params,

    /// Optional direct or fast multipole evaluator for repeated queries.
    ///
    /// Skipped during serialization.
    #[serde(skip, default)]
    evaluator: Option<Evaluator>,

    /// Requested evaluation bounds before transforms or FMM root padding.
    #[serde(skip, default)]
    evaluation_extents: Option<Vec<f64>>,

    /// Optional global trend transform (anisotropy / rotation).
    global_trend: Option<GlobalTrendTransform>,

    /// Interpolation order measured for the fitting FMM, which evaluators reuse unless
    /// [`FmmParams::accuracy`](crate::config::FmmParams::accuracy) is set. `None` when no
    /// order was measured (explicit accuracy, a direct solve, or a model saved without it).
    #[serde(default)]
    fitted_interpolation_order: Option<usize>,

    /// Optional callback for reporting solver progress.
    /// Skipped during serialization.
    #[serde(skip, default)]
    pub(crate) progress_callback: Option<Arc<dyn ProgressSink>>,
}

impl RBFInterpolator {
    /// Creates a new [`RBFInterpolatorBuilder`] for the given points,
    /// values, and kernel settings.
    ///
    /// This is the way to construct an interpolator.
    pub fn builder(
        points: Mat<f64>,
        point_values: Mat<f64>,
        interpolant_settings: InterpolantSettings,
    ) -> RBFInterpolatorBuilder {
        RBFInterpolatorBuilder::new(points, point_values, interpolant_settings)
    }

    fn new(
        points: Mat<f64>,
        point_values: Mat<f64>,
        interpolant_settings: InterpolantSettings,
        global_trend: Option<GlobalTrend>,
        params: Params,
        progress_callback: Option<Arc<dyn ProgressSink>>,
    ) -> Self {
        let solver_start = Instant::now();

        let dimensions = points.ncols();

        assert!(
            (1..=3).contains(&dimensions),
            "Unsupported number of dimensions: {}",
            dimensions
        );

        let interpolant_settings = Arc::new({
            let mut ks = interpolant_settings;
            ks.set_basis_size(&dimensions);
            ks
        });

        let (mut unique_points, unique_point_values) = if params.test_unique {
            let idx = remove_duplicates(points.as_ref(), &interpolant_settings);

            if idx.len() == points.nrows() {
                (points, point_values)
            } else {
                if let Some(sink) = &progress_callback {
                    sink.emit(ProgressMsg::DuplicatesRemoved {
                        num_duplicates: points.nrows() - idx.len(),
                    });
                }
                (
                    ferreus_rbf_utils::select_mat_rows(points.as_ref(), &idx),
                    ferreus_rbf_utils::select_mat_rows(point_values.as_ref(), &idx),
                )
            }
        } else {
            (points, point_values)
        };

        let global_trend_transform = match global_trend.is_some() {
            true => {
                let center = get_center(&unique_points);
                let global_trend_transform =
                    GlobalTrendTransform::new(center, global_trend.unwrap());
                unique_points = global_trend_transform.transform_points(unique_points.as_ref());
                Some(global_trend_transform)
            }
            false => None,
        };

        let mut interpolator = Self {
            points: Arc::new(unique_points),
            point_values: unique_point_values,
            coefficients: Coefficients {
                point_coefficients: Mat::<f64>::new(),
                poly_coefficients: None,
            },
            interpolant_settings,
            translation_factor: Vec::default(),
            scale_factor: Vec::default(),
            params: params,
            evaluator: None,
            evaluation_extents: None,
            global_trend: global_trend_transform,
            fitted_interpolation_order: None,
            progress_callback: progress_callback,
        };

        interpolator.setup_and_solve();

        let solver_duration = solver_start.elapsed();

        if let Some(sink) = &interpolator.progress_callback {
            let msg = format!(
                "Took {:?} to solve RBF for {} points using the following settings:\n\
                Kernel: {:?}, Polynomial degree: {}\n\
                Fitting accuracy: {:?}, Tolerance type: {:?}",
                solver_duration,
                interpolator.points.nrows(),
                interpolator.interpolant_settings.kernel_type,
                interpolator.interpolant_settings.polynomial_degree,
                interpolator.interpolant_settings.fitting_accuracy.tolerance,
                interpolator
                    .interpolant_settings
                    .fitting_accuracy
                    .tolerance_type,
            );

            sink.emit(ProgressMsg::Message { message: msg });
        }

        interpolator
    }

    fn setup_and_solve(&mut self) {
        let num_points = self.points.nrows();
        let num_val_cols = self.point_values.ncols();

        if self.interpolant_settings.basis_size != 0 {
            (self.translation_factor, self.scale_factor) =
                common::get_cheb_cube_scaling_factors(&self.points);
        }

        if num_points < self.params.naive_solve_threshold {
            let naive_point_indices: Vec<usize> = (0..num_points as usize).into_iter().collect();
            let mut naive_domain = Domain::new(naive_point_indices);

            naive_domain.internal_points_mask =
                vec![true; naive_domain.overlapping_point_indices.len()];

            naive_domain.factorise(
                self.points.as_mat_ref(),
                self.interpolant_settings.clone(),
                true,
                &self.global_trend,
            );

            let domain_coefficients =
                naive_domain.solve(&self.point_values.as_ref(), faer::get_global_parallelism());

            let mut global_point_coefficients = Mat::<f64>::zeros(num_points, num_val_cols);

            naive_domain
                .overlapping_point_indices
                .iter()
                .enumerate()
                .for_each(|(idx, global)| {
                    global_point_coefficients
                        .row_mut(*global)
                        .copy_from(domain_coefficients.point_coefficients.row(idx));
                });

            self.coefficients = Coefficients::new(
                global_point_coefficients,
                domain_coefficients.poly_coefficients,
            );
        } else {
            let sparse_tree = true;

            let accuracy = self.fmm_accuracy();
            let kernel_params: KernelParams = (*self.interpolant_settings).into();
            let extents = ferreus_rbf_utils::get_pointarray_extents(self.points.as_mat_ref());

            // The order is needed up front to size the leaves for fitting. Unless the FMM
            // accuracy is set explicitly, it is a first guess that is checked below against
            // the measured error of the matvec.
            let initial_order =
                FmmTree::interpolation_order_for_accuracy(kernel_params, accuracy, &extents);

            let points = self.points.clone();
            let fmm_params = self.params.fmm_params;
            let build_tree = |order: usize| {
                FmmTree::new(
                    points.clone(),
                    accuracy,
                    kernel_params,
                    sparse_tree,
                    None,
                    Some(fmm_params.to_bbfmm_params(points.ncols(), Some(order))),
                )
            };

            let fmm_tree = Mutex::new(build_tree(initial_order));

            let mut monomial_matrix: Option<Mat<f64>> = None;
            let mut orthonormal_poly: Option<Mat<f64>> = None;

            let mut rhs = self.point_values.clone();

            if self.interpolant_settings.basis_size != 0 {
                let monomial_points = match self.global_trend.is_some() {
                    true => {
                        let gt = self.global_trend.as_ref().unwrap();
                        Arc::new(gt.inverse_transform_points(&self.points))
                    }
                    false => self.points.clone(),
                };

                monomial_matrix = Some(polynomials::evaluate_monomials(
                    monomial_points.as_mat_ref(),
                    &self.interpolant_settings.polynomial_degree,
                    &self.interpolant_settings.basis_size,
                    &self.translation_factor,
                    &self.scale_factor,
                ));

                let qr = monomial_matrix.as_ref().unwrap().qr();

                orthonormal_poly = Some(qr.compute_thin_Q());

                rhs = concat![
                    [rhs],
                    [Mat::<f64>::zeros(
                        self.interpolant_settings.basis_size,
                        num_val_cols
                    )]
                ];
            }

            let ddm_tree = DDMTree::new(
                self.points.as_mat_ref(),
                &self.interpolant_settings,
                self.params.ddm_params,
                &self.global_trend,
            );

            let ddm_tree = Mutex::new(ddm_tree);

            let iterative_solver = IterativeSolver {
                fmm_tree: fmm_tree,
                ddm_tree: ddm_tree,
                monomial_matrix: monomial_matrix,
                orthonormal_poly: orthonormal_poly,
                interpolant_settings: self.interpolant_settings.clone(),
            };

            let matvec = |x: MatRef<f64>| iterative_solver.matvec(x);
            let precon = |r: MatRef<f64>| iterative_solver.precon(r);

            // n = number of RBF points, m = basis_size (may be 0)
            let n = num_points;
            let m = self.interpolant_settings.basis_size;

            let select_order = self.params.fmm_params.accuracy.is_none();
            let seed_fgmres = self.params.solver_type == Solvers::FGMRES;

            // Starting weights for each right-hand side: one preconditioner application, the
            // first direction FGMRES would take from a zero initial guess, and their product
            // with the system matrix. They measure the matvec error for choosing the order,
            // then seed FGMRES so that neither is computed twice.
            let (starting_weights, mut starting_products) = if select_order || seed_fgmres {
                let weights: Vec<Mat<f64>> = (0..num_val_cols)
                    .map(|col| precon(rhs.submatrix(0, col, rhs.nrows(), 1)))
                    .collect();
                let products = weights.iter().map(|w| matvec(w.as_ref())).collect();
                (weights, products)
            } else {
                (Vec::new(), Vec::new())
            };

            if select_order {
                let selection = select_fitting_order(
                    &iterative_solver,
                    self.points.as_mat_ref(),
                    kernel_params,
                    self.params.direct_eval_batch_size,
                    &starting_weights,
                    starting_products,
                    initial_order,
                    self.fitting_tolerance() * FITTING_MATVEC_ERROR_FRACTION,
                    &build_tree,
                    &extents,
                );
                starting_products = selection.products;
                self.fitted_interpolation_order = Some(selection.order);

                if let Some(sink) = &self.progress_callback {
                    sink.emit(ProgressMsg::Message {
                        message: format!(
                            "FMM interpolation order {} (sampled matvec error {:.2e}, target {:.2e})",
                            selection.order,
                            selection.error,
                            self.fitting_tolerance() * FITTING_MATVEC_ERROR_FRACTION,
                        ),
                    });
                }
            }

            let mut point_coefficients = Mat::<f64>::zeros(n, num_val_cols);
            let mut poly_coefficients = match m != 0 {
                true => Some(Mat::<f64>::zeros(m, num_val_cols)),
                false => None,
            };

            for col in 0..num_val_cols {
                let all_coefficients = match self.params.solver_type {
                    Solvers::FGMRES => iterative_solvers::fgmres(
                        &matvec,
                        rhs.submatrix(0, col, rhs.nrows(), 1),
                        Some(&precon),
                        None,
                        seed_fgmres
                            .then(|| (starting_weights[col].as_ref(), starting_products[col].as_ref())),
                        20,
                        5,
                        &self.interpolant_settings.fitting_accuracy,
                        self.progress_callback.clone(),
                    ),
                    Solvers::DDM => iterative_solvers::schwarz_ddm_solver(
                        &matvec,
                        rhs.submatrix(0, col, rhs.nrows(), 1),
                        Some(&precon),
                        100,
                        &self.interpolant_settings.fitting_accuracy,
                        self.progress_callback.clone(),
                    ),
                };

                if m != 0 {
                    // all_coefficients is (n + m) x 1 -> split into (n x 1, m x 1)
                    let (rbf_part, poly_part) = all_coefficients.split_at_row(n);

                    // Fill the destination columns (sizes match: n x 1 and m x 1)
                    point_coefficients.col_mut(col).copy_from(rbf_part.col(0));

                    if let Some(poly) = poly_coefficients.as_mut() {
                        poly.col_mut(col).copy_from(poly_part.col(0));
                    }
                } else {
                    // No polynomial basis: all_coefficients should be (n x 1)
                    point_coefficients
                        .col_mut(col)
                        .copy_from(all_coefficients.col(0));
                }
            }

            self.coefficients = Coefficients::new(point_coefficients, poly_coefficients);
        }

        if let Some(gt) = &self.global_trend {
            self.points = Arc::new(gt.inverse_transform_points(&self.points));
        }
    }

    /// Creates an [`RBFInterpolator`] from pre-solved coefficients.
    ///
    /// Use this when you already have solved RBF coefficients (e.g., from a
    /// previous 'build' or external source) and want to perform evaluation
    /// without re-solving the system.
    ///
    /// ### Parameters
    /// - `points`: Coordinates of the data points used to solve the system.
    /// - `coefficients`: Pre-solved [`Coefficients`] containing point and
    ///   optional polynomial coefficients.
    /// - `interpolant_settings`: Configuration of the RBF kernel, must match
    ///   the settings used when solving.
    /// - `params`: Optional solver/algorithm parameters (used for thread pool
    ///   configuration during evaluation).
    /// - `target_extents`: Optional target domain extents to use for building
    ///   the evaluator. If provided, the evaluator will be built with the union
    ///   of source point extents and target extents. Format:
    ///   `[x_min, y_min, z_min, x_max, y_max, z_max]`.
    /// ```
    pub fn from_coefficients(
        points: Mat<f64>,
        coefficients: Coefficients,
        interpolant_settings: InterpolantSettings,
        params: Option<Params>,
        target_extents: Option<Vec<f64>>,
    ) -> Self {
        let dimensions = points.ncols();

        assert!(
            (1..=3).contains(&dimensions),
            "Unsupported number of dimensions: {}",
            dimensions
        );

        let interpolant_settings = Arc::new({
            let mut ks = interpolant_settings;
            ks.set_basis_size(&dimensions);
            ks
        });

        let params =
            params.unwrap_or_else(|| Params::builder(interpolant_settings.kernel_type).build());

        // Compute scaling factors for polynomial evaluation if needed
        let (translation_factor, scale_factor) = if interpolant_settings.basis_size != 0 {
            common::get_cheb_cube_scaling_factors(&points)
        } else {
            (Vec::default(), Vec::default())
        };

        let mut interpolator = Self {
            points: Arc::new(points),
            point_values: Mat::<f64>::new(), // Empty - not needed for evaluation only
            coefficients,
            interpolant_settings,
            translation_factor,
            scale_factor,
            params,
            evaluator: None,
            evaluation_extents: None,
            global_trend: None,
            fitted_interpolation_order: None,
            progress_callback: None,
        };

        // If target extents are provided, build evaluator with union of source and target extents
        if let Some(target_ext) = target_extents {
            let source_extents =
                ferreus_rbf_utils::get_pointarray_extents(interpolator.points.as_mat_ref());
            let combined_extents = union_extents(&source_extents, &target_ext);
            interpolator.build_evaluator(Some(combined_extents));
        }

        interpolator
    }

    /// Internal: accuracy of the FMM far-field approximation.
    ///
    /// [`FmmParams::accuracy`](crate::config::FmmParams::accuracy) if set, otherwise the
    /// fitting tolerance / 100, in the units of the data values. When fitting without an
    /// explicit accuracy, this only sets the first guess of the order (see
    /// `select_fitting_order`), and evaluators reuse the measured order.
    fn fmm_accuracy(&self) -> f64 {
        self.params
            .fmm_params
            .accuracy
            .unwrap_or_else(|| self.fitting_tolerance() / 100.0)
    }

    /// Internal: the fitting tolerance in the units of the data values.
    fn fitting_tolerance(&self) -> f64 {
        let fitting_accuracy = self.interpolant_settings.fitting_accuracy;
        match fitting_accuracy.tolerance_type {
            FittingAccuracyType::Absolute => fitting_accuracy.tolerance,
            // A relative tolerance is a fraction of the initial mismatch, the data values,
            // so it is scaled by their root mean square.
            FittingAccuracyType::Relative => {
                let num_values = (self.point_values.nrows() * self.point_values.ncols()) as f64;
                fitting_accuracy.tolerance * self.point_values.norm_l2() / num_values.sqrt()
            }
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    /// Internal: build and configure an FMM evaluator for this interpolator.
    ///
    /// - Applies `global_trend` to `points` and (if provided) to the `extents` via
    ///   corner transformation before building the tree.
    /// - If `extents` is `None`, derives them from the (possibly transformed) points.
    /// - `sparse`: enable sparse/leaf-only evaluation strategies (used when evaluating
    ///   at the source points).
    fn _setup_fmmtree(
        &self,
        sparse: bool,
        extents: Option<Vec<f64>>,
        target_points: Option<EvaluationTargets<'_>>,
    ) -> FmmTree {
        let mut points = self.points.clone();

        let mut evaluator_extents = extents.clone();

        if let Some(gt) = &self.global_trend {
            points = gt.transform_points(points.as_mat_ref()).into();

            if evaluator_extents.is_some() {
                let dimensions = self.points.ncols();
                let evaluator_extents_ref = evaluator_extents.unwrap();
                let mins = &evaluator_extents_ref[..dimensions];
                let maxs = &evaluator_extents_ref[dimensions..];

                let corner_mat = bounding_box_corners(mins, maxs);
                let transformed = gt.transform_points(corner_mat.as_ref());
                evaluator_extents = Some(ferreus_rbf_utils::get_pointarray_extents(
                    transformed.as_ref(),
                ));
            }
        }

        if evaluator_extents.is_none() {
            evaluator_extents = Some(ferreus_rbf_utils::get_pointarray_extents(
                points.as_mat_ref(),
            ));
        }

        let transformed_targets = match (target_points, &self.global_trend) {
            (Some(EvaluationTargets::Points(points)), Some(gt)) => {
                Some(gt.transform_points(points))
            }
            _ => None,
        };
        let targets = if let Some(points) = transformed_targets.as_ref() {
            Some(EvaluationTargets::Points(points.as_ref()))
        } else if self.global_trend.is_some() {
            // A transformed world grid is not axis aligned in tree coordinates.
            None
        } else {
            target_points
        };

        // Reuse the measured fitting order: choosing one from the accuracy alone can be far
        // higher for a kernel with a kink, such as a range or a compact support.
        let mut bbfmm_params = self.params.fmm_params.to_bbfmm_params(self.points.ncols(), None);
        if self.params.fmm_params.accuracy.is_none() {
            bbfmm_params.interpolation_order = self.fitted_interpolation_order;
        }

        let tree = FmmTree::new_with_targets(
            points,
            self.fmm_accuracy(),
            (*self.interpolant_settings).into(),
            sparse,
            evaluator_extents,
            Some(bbfmm_params),
            targets,
        );

        tree
    }

    /// Internal: build and configure an evaluator.
    ///
    /// If the number of source points is less than the [`Params::direct_eval_threshold`] paramameter then
    /// a direct evaluator will be used, otherwise an FMM evaluator will be used.
    fn _setup_evaluator(
        &self,
        sparse: bool,
        extents: Option<Vec<f64>>,
        mode: FmmEvaluatorMode,
        target_points: Option<EvaluationTargets<'_>>,
    ) -> Evaluator {
        if self.points.nrows() < self.params.direct_eval_threshold {
            let source_points = match &self.global_trend {
                Some(gt) => Arc::new(gt.transform_points(self.points.as_mat_ref())),
                None => self.points.clone(),
            };
            Evaluator::Direct {
                source_points,
                kernel_params: (*self.interpolant_settings).into(),
                batch_size: self.params.direct_eval_batch_size,
            }
        } else {
            let mut tree = self._setup_fmmtree(sparse, extents, target_points);
            let weights = self.coefficients.point_coefficients.as_mat_ref();
            tree.set_weights(weights);
            if matches!(mode, FmmEvaluatorMode::Leaves) {
                tree.set_local_coefficients();
            }
            Evaluator::Fmm(Box::new(tree))
        }
    }

    fn _get_evaluator_union_extents(
        &self,
        target_points: Option<EvaluationTargets<'_>>,
        target_extents: Option<&Vec<f64>>,
    ) -> Vec<f64> {
        let source_extents = ferreus_rbf_utils::get_pointarray_extents(self.points.as_mat_ref());
        let target_extents = match target_points {
            Some(EvaluationTargets::Points(points)) => {
                Some(ferreus_rbf_utils::get_pointarray_extents(points))
            }
            Some(EvaluationTargets::Grid(grid)) => Some(grid.extents()),
            None => target_extents.cloned(),
        };

        let combined_extents = match target_extents.is_some() {
            true => union_extents(&source_extents, target_extents.unwrap().as_slice()),
            false => source_extents,
        };

        combined_extents
    }

    /// Evaluate the interpolant at `target_points` using a **one-shot** evaluator.
    ///
    /// This is the most convenient way to evaluate a single batch: it builds a
    /// temporary evaluator, evaluates, and discards it. Below `direct_eval_threshold`,
    /// kernel sums are evaluated directly; otherwise an FMM tree is used. If a
    /// `global_trend` is present, the target points are transformed for evaluation.
    ///
    /// For FMM, extents are computed as the **union** of source and target point
    /// bounding boxes to ensure all targets can be assigned to tree boxes.
    ///
    /// ### Returns
    /// A `(n_targets × n_value_channels)` matrix of interpolated values.
    ///
    /// ### Accuracy & performance
    /// For repeated evaluations (e.g. meshing, isosurfacing), prefer
    /// [`RBFInterpolator::build_evaluator`] + [`RBFInterpolator::evaluate_targets`] to amortize setup cost.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # use faer::Mat;
    /// # let (rbfi, targets): (RBFInterpolator, Mat<f64>) = unimplemented!();
    /// let values = rbfi.evaluate(targets.as_ref());
    /// ```
    pub fn evaluate(&self, target_points: MatRef<f64>) -> Mat<f64> {
        let target_points = EvaluationTargets::Points(target_points);
        let sparse = false;

        let extents = if self.points.nrows() < self.params.direct_eval_threshold {
            None
        } else {
            Some(self._get_evaluator_union_extents(Some(target_points), None))
        };

        let mut evaluator =
            self._setup_evaluator(sparse, extents, FmmEvaluatorMode::Full, Some(target_points));

        let evaluator_params = EvaluatorParams {
            evaluator: &mut evaluator,
            target_points: target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: false,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Full,
        };

        let (interpolated_values, _) =
            _evaluate(evaluator_params).unwrap_or_else(panic_on_fmm_error);

        interpolated_values
    }

    /// Evaluate the interpolant and its gradient at `target_points` using a **one-shot** evaluator.
    ///
    /// This is the most convenient way to evaluate a single batch: it builds a
    /// temporary evaluator, evaluates, and discards it. Below `direct_eval_threshold`,
    /// kernel sums are evaluated directly; otherwise an FMM tree is used. If a
    /// `global_trend` is present, the target points are transformed for evaluation.
    ///
    /// For FMM, extents are computed as the **union** of source and target point
    /// bounding boxes to ensure all targets can be assigned to tree boxes.
    ///
    /// ### Returns
    /// A `(n_targets × n_value_channels)` matrix of interpolated values.
    ///
    /// ### Accuracy & performance
    /// For repeated evaluations (e.g. meshing, isosurfacing), prefer
    /// [`RBFInterpolator::build_evaluator`] + [`RBFInterpolator::evaluate_targets`] to amortize setup cost.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # use faer::Mat;
    /// # let (rbfi, targets): (RBFInterpolator, Mat<f64>) = unimplemented!();
    /// let (values, gradients) = rbfi.evaluate_with_gradients(targets.as_ref());
    /// ```
    pub fn evaluate_with_gradients(&self, target_points: MatRef<f64>) -> (Mat<f64>, Mat<f64>) {
        let target_points = EvaluationTargets::Points(target_points);
        let sparse = false;

        let extents = if self.points.nrows() < self.params.direct_eval_threshold {
            None
        } else {
            Some(self._get_evaluator_union_extents(Some(target_points), None))
        };

        let mut evaluator =
            self._setup_evaluator(sparse, extents, FmmEvaluatorMode::Full, Some(target_points));

        let evaluator_params = EvaluatorParams {
            evaluator: &mut evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: true,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Full,
        };

        let (interpolated_values, gradients) =
            _evaluate(evaluator_params).unwrap_or_else(panic_on_fmm_error);

        (interpolated_values, gradients.unwrap())
    }

    /// Evaluate the interpolant **at the original source points**.
    ///
    /// Useful for **convergence checks** and diagnostics.
    ///
    /// - When `add_nugget = true`, the diagonal “nugget” term is added back so the
    ///   evaluated values should match the input samples to within the solver’s
    ///   tolerance (undoing any smoothing from the nugget).  
    /// - When `add_nugget = false`, you observe the smoothed/regularised fit.
    ///
    /// ### Returns
    /// A `(n_sources × n_value_channels)` matrix of values at the training sites.
    ///
    /// ### Notes
    /// This path uses a sparse/leaf-only evaluation strategy optimized for
    /// source-point queries.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let rbfi: RBFInterpolator = unimplemented!();
    /// // Check solved system residuals with nugget restored
    /// let fitted = rbfi.evaluate_at_source(true);
    /// ```
    pub fn evaluate_at_source(&self, add_nugget: bool) -> Mat<f64> {
        let sparse = true;

        let mut evaluator = self._setup_evaluator(sparse, None, FmmEvaluatorMode::Full, None);

        let evaluator_params = EvaluatorParams {
            evaluator: &mut evaluator,
            target_points: EvaluationTargets::Points(self.points.as_mat_ref()),
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: false,
            add_nugget: add_nugget,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Full,
        };

        let (interpolated_values, _) =
            _evaluate(evaluator_params).unwrap_or_else(panic_on_fmm_error);

        interpolated_values
    }

    /// Build and store a direct or FMM evaluator for **repeated evaluations**.
    ///
    /// Use this when you’ll call [`RBFInterpolator::evaluate_targets`] many times.
    /// The evaluator is constructed once and saved inside the interpolator.
    /// Below `direct_eval_threshold`, direct evaluation ignores `extents` and
    /// accepts targets anywhere; the extent restrictions below apply only to FMM.
    ///
    /// ### Extents
    /// - If `extents` is `Some`, they define the evaluator domain
    ///   `[min_0.., max_0..]` and **must cover all future target points**.
    /// - If `extents` is `None`, extents are derived from the (transformed, if
    ///   applicable) source points.
    ///
    /// ### Panics
    /// - With FMM, evaluating targets **outside** the stored extents will make the backend
    ///   unable to assign them to tree boxes and will **panic**. Use a sufficiently
    ///   generous domain when building the evaluator.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::{RBFInterpolator};
    /// # let mut rbfi: RBFInterpolator = unimplemented!();
    /// // Build from source-point extents
    /// rbfi.build_evaluator(None);
    /// ```
    pub fn build_evaluator(&mut self, extents: Option<Vec<f64>>) {
        let requested = extents
            .unwrap_or_else(|| ferreus_rbf_utils::get_pointarray_extents(self.points.as_mat_ref()));
        let bounds = self._get_evaluator_union_extents(None, Some(&requested));
        self.evaluator =
            Some(self._setup_evaluator(false, Some(bounds), FmmEvaluatorMode::Leaves, None));
        self.evaluation_extents = Some(requested);
    }

    /// Build and store a direct or FMM evaluator for **repeated grid evaluations**.
    ///
    /// Use this when you’ll call [`RBFInterpolator::evaluate_grid_targets`] or
    /// [`RBFInterpolator::evaluate_grid_targets_with_gradients`] many times.
    /// The evaluator is constructed once and saved inside the interpolator. For FMM,
    /// local coefficients are prepared for reuse. When no `global_trend` is present,
    /// the grid also guides FMM evaluator tree refinement.
    /// Below `direct_eval_threshold`, direct evaluation accepts targets anywhere;
    /// the extent restrictions below apply only to FMM.
    ///
    /// ### Extents & spacing
    /// - `extents` defines the requested world-coordinate domain `[min_0.., max_0..]`
    ///   and **must cover all future grid targets**. The FMM domain is built from the
    ///   **union** of these bounds and the source-point bounding box.
    /// - `spacing` gives the positive sample spacing on each axis. Samples begin at
    ///   the lower bounds; the final sample may fall short of the upper bound.
    /// - If a `global_trend` is present, the evaluator domain is transformed consistently
    ///   with the source points.
    ///
    /// ### Returns
    /// `Ok(())` once the evaluator and requested evaluation bounds have been stored.
    ///
    /// ### Errors
    /// - If the bounds or spacing are invalid, the grid dimensionality differs from
    ///   the interpolator, or the sample count exceeds `usize`.
    /// - With FMM, later grid evaluations return an error if targets cannot be assigned
    ///   to tree boxes. Use a sufficiently generous domain when building the evaluator.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let mut rbfi: RBFInterpolator = unimplemented!();
    /// // Build for a 3D world-coordinate grid
    /// let extents = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0];
    /// let spacing = [0.5, 0.5, 0.5];
    /// rbfi.build_grid_evaluator(&extents, &spacing)?;
    /// let values = rbfi.evaluate_grid_targets(&extents, &spacing)?;
    /// # Ok::<(), ferreus_bbfmm::FmmError>(())
    /// ```
    pub fn build_grid_evaluator(
        &mut self,
        extents: &[f64],
        spacing: &[f64],
    ) -> Result<(), FmmError> {
        let definition = TargetGrid::from_spacing(extents, spacing)?;
        if spacing.len() != self.points.ncols() {
            return Err(FmmError::InvalidTargets("grid and RBF dimensions differ"));
        }
        let bounds = self._get_evaluator_union_extents(None, Some(&extents.to_vec()));
        self.evaluator = Some(self._setup_evaluator(
            false,
            Some(bounds),
            FmmEvaluatorMode::Leaves,
            Some(EvaluationTargets::Grid(&definition)),
        ));
        self.evaluation_extents = Some(extents.to_vec());
        Ok(())
    }

    /// Evaluate the interpolant on a regular grid using a **one-shot** evaluator.
    ///
    /// This is the most convenient way to evaluate a single grid: it builds a
    /// temporary evaluator, evaluates, and discards it. Below `direct_eval_threshold`,
    /// kernel sums are evaluated directly; otherwise an FMM tree is used. If a
    /// `global_trend` is present, grid targets are transformed for evaluation.
    ///
    /// For FMM, extents are computed as the **union** of source and requested grid
    /// bounding boxes to ensure all targets can be assigned to tree boxes.
    ///
    /// ### Extents & spacing
    /// - `extents` defines the world-coordinate grid bounds `[min_0.., max_0..]`.
    /// - `spacing` gives the positive sample spacing on each axis. Samples begin at
    ///   the lower bounds; the final sample may fall short of the upper bound.
    /// - Target coordinates are generated as needed, without storing the complete
    ///   coordinate matrix. Output rows use **C order**, with the last axis varying fastest.
    ///
    /// ### Returns
    /// A `(n_targets × n_value_channels)` matrix of interpolated values.
    ///
    /// ### Errors
    /// - If the bounds or spacing are invalid, the grid dimensionality differs from
    ///   the interpolator, or the sample count exceeds `usize`.
    /// - With FMM, if grid targets cannot be assigned to tree boxes.
    ///
    /// ### Accuracy & performance
    /// For repeated evaluations (e.g. meshing, isosurfacing), prefer
    /// [`RBFInterpolator::build_grid_evaluator`] +
    /// [`RBFInterpolator::evaluate_grid_targets`] to amortize setup cost.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let rbfi: RBFInterpolator = unimplemented!();
    /// let extents = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0];
    /// let spacing = [0.5, 0.5, 0.5];
    /// let values = rbfi.evaluate_grid(&extents, &spacing)?;
    /// # Ok::<(), ferreus_bbfmm::FmmError>(())
    /// ```
    pub fn evaluate_grid(&self, extents: &[f64], spacing: &[f64]) -> Result<Mat<f64>, FmmError> {
        let definition = TargetGrid::from_spacing(extents, spacing)?;
        if spacing.len() != self.points.ncols() {
            return Err(FmmError::InvalidTargets("grid and RBF dimensions differ"));
        }
        let target_points = EvaluationTargets::Grid(&definition);
        let bounds = self._get_evaluator_union_extents(None, Some(&extents.to_vec()));
        let mut temporary = self._setup_evaluator(
            false,
            Some(bounds),
            FmmEvaluatorMode::Full,
            Some(target_points),
        );
        let evaluator = &mut temporary;
        let (values, gradients) = _evaluate(EvaluatorParams {
            evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: false,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Full,
        })?;
        let _ = gradients;
        Ok(values)
    }

    /// Evaluate the interpolant and its gradient on a regular grid using a **one-shot** evaluator.
    ///
    /// This is the most convenient way to evaluate a single grid: it builds a
    /// temporary evaluator, evaluates, and discards it. Below `direct_eval_threshold`,
    /// kernel sums are evaluated directly; otherwise an FMM tree is used. If a
    /// `global_trend` is present, grid targets are transformed for evaluation.
    ///
    /// For FMM, extents are computed as the **union** of source and requested grid
    /// bounding boxes to ensure all targets can be assigned to tree boxes.
    ///
    /// ### Extents & spacing
    /// - `extents` defines the world-coordinate grid bounds `[min_0.., max_0..]`.
    /// - `spacing` gives the positive sample spacing on each axis. Samples begin at
    ///   the lower bounds; the final sample may fall short of the upper bound.
    /// - Target coordinates are generated as needed, without storing the complete
    ///   coordinate matrix. Output rows use **C order**, with the last axis varying fastest.
    ///
    /// ### Returns
    /// A pair of matrices: values of shape `(n_targets × n_value_channels)` and
    /// gradients of shape `(n_targets × (n_value_channels * dimensions))`.
    /// Gradient columns are grouped by value channel, with one column per axis.
    ///
    /// ### Errors
    /// - If the bounds or spacing are invalid, the grid dimensionality differs from
    ///   the interpolator, or the sample count exceeds `usize`.
    /// - With FMM, if grid targets cannot be assigned to tree boxes.
    /// - If gradient evaluation is not supported by the kernel.
    ///
    /// ### Accuracy & performance
    /// For repeated evaluations (e.g. meshing, isosurfacing), prefer
    /// [`RBFInterpolator::build_grid_evaluator`] +
    /// [`RBFInterpolator::evaluate_grid_targets_with_gradients`] to amortize setup cost.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let rbfi: RBFInterpolator = unimplemented!();
    /// let extents = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0];
    /// let spacing = [0.5, 0.5, 0.5];
    /// let (values, gradients) = rbfi.evaluate_grid_with_gradients(&extents, &spacing)?;
    /// # Ok::<(), ferreus_bbfmm::FmmError>(())
    /// ```
    pub fn evaluate_grid_with_gradients(
        &self,
        extents: &[f64],
        spacing: &[f64],
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        let definition = TargetGrid::from_spacing(extents, spacing)?;
        if spacing.len() != self.points.ncols() {
            return Err(FmmError::InvalidTargets("grid and RBF dimensions differ"));
        }
        let target_points = EvaluationTargets::Grid(&definition);
        let bounds = self._get_evaluator_union_extents(None, Some(&extents.to_vec()));
        let mut temporary = self._setup_evaluator(
            false,
            Some(bounds),
            FmmEvaluatorMode::Full,
            Some(target_points),
        );
        let evaluator = &mut temporary;
        let (values, gradients) = _evaluate(EvaluatorParams {
            evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: true,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Full,
        })?;
        Ok((values, gradients.unwrap()))
    }

    /// Evaluate the interpolant on a regular grid using the **stored evaluator**.
    ///
    /// This is the fast path for repeated calls. Build the evaluator first with
    /// [`RBFInterpolator::build_grid_evaluator`] or [`RBFInterpolator::build_evaluator`].
    /// If a `global_trend` is present, grid targets are transformed consistently
    /// with the stored evaluator.
    ///
    /// ### Extents & spacing
    /// - `extents` defines the world-coordinate grid bounds `[min_0.., max_0..]`.
    /// - `spacing` gives the positive sample spacing on each axis. Samples begin at
    ///   the lower bounds; the final sample may fall short of the upper bound.
    /// - Target coordinates are generated as needed, without storing the complete
    ///   coordinate matrix. Output rows use **C order**, with the last axis varying fastest.
    ///
    /// ### Returns
    /// A `(n_targets × n_value_channels)` matrix of interpolated values.
    ///
    /// ### Errors
    /// - If the bounds or spacing are invalid, the grid dimensionality differs from
    ///   the interpolator, or the sample count exceeds `usize`.
    /// - If called before building an evaluator.
    /// - With FMM, if any grid targets cannot be assigned to the stored tree boxes.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let mut rbfi: RBFInterpolator = unimplemented!();
    /// let extents = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0];
    /// let spacing = [0.5, 0.5, 0.5];
    /// rbfi.build_grid_evaluator(&extents, &spacing)?;
    /// let values = rbfi.evaluate_grid_targets(&extents, &spacing)?;
    /// # Ok::<(), ferreus_bbfmm::FmmError>(())
    /// ```
    pub fn evaluate_grid_targets(
        &mut self,
        extents: &[f64],
        spacing: &[f64],
    ) -> Result<Mat<f64>, FmmError> {
        let definition = TargetGrid::from_spacing(extents, spacing)?;
        if spacing.len() != self.points.ncols() {
            return Err(FmmError::InvalidTargets("grid and RBF dimensions differ"));
        }
        let target_points = EvaluationTargets::Grid(&definition);
        let evaluator = self.evaluator.as_mut().ok_or(FmmError::InvalidTargets(
            "call build_evaluator or build_grid_evaluator first",
        ))?;
        let (values, gradients) = _evaluate(EvaluatorParams {
            evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: false,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Leaves,
        })?;
        let _ = gradients;
        Ok(values)
    }

    /// Evaluate the interpolant and its gradient on a regular grid using the **stored evaluator**.
    ///
    /// This is the fast path for repeated calls. Build the evaluator first with
    /// [`RBFInterpolator::build_grid_evaluator`] or [`RBFInterpolator::build_evaluator`].
    /// If a `global_trend` is present, grid targets are transformed consistently
    /// with the stored evaluator.
    ///
    /// ### Extents & spacing
    /// - `extents` defines the world-coordinate grid bounds `[min_0.., max_0..]`.
    /// - `spacing` gives the positive sample spacing on each axis. Samples begin at
    ///   the lower bounds; the final sample may fall short of the upper bound.
    /// - Target coordinates are generated as needed, without storing the complete
    ///   coordinate matrix. Output rows use **C order**, with the last axis varying fastest.
    ///
    /// ### Returns
    /// A pair of matrices: values of shape `(n_targets × n_value_channels)` and
    /// gradients of shape `(n_targets × (n_value_channels * dimensions))`.
    /// Gradient columns are grouped by value channel, with one column per axis.
    ///
    /// ### Errors
    /// - If the bounds or spacing are invalid, the grid dimensionality differs from
    ///   the interpolator, or the sample count exceeds `usize`.
    /// - If called before building an evaluator.
    /// - With FMM, if any grid targets cannot be assigned to the stored tree boxes.
    /// - If gradient evaluation is not supported by the kernel.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let mut rbfi: RBFInterpolator = unimplemented!();
    /// let extents = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0];
    /// let spacing = [0.5, 0.5, 0.5];
    /// rbfi.build_grid_evaluator(&extents, &spacing)?;
    /// let (values, gradients) = rbfi.evaluate_grid_targets_with_gradients(&extents, &spacing)?;
    /// # Ok::<(), ferreus_bbfmm::FmmError>(())
    /// ```
    pub fn evaluate_grid_targets_with_gradients(
        &mut self,
        extents: &[f64],
        spacing: &[f64],
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        let definition = TargetGrid::from_spacing(extents, spacing)?;
        if spacing.len() != self.points.ncols() {
            return Err(FmmError::InvalidTargets("grid and RBF dimensions differ"));
        }
        let target_points = EvaluationTargets::Grid(&definition);
        let evaluator = self.evaluator.as_mut().ok_or(FmmError::InvalidTargets(
            "call build_evaluator or build_grid_evaluator first",
        ))?;
        let (values, gradients) = _evaluate(EvaluatorParams {
            evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: true,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Leaves,
        })?;
        Ok((values, gradients.unwrap()))
    }

    /// Get the requested world-coordinate bounds of the **stored evaluator**.
    ///
    /// These are the bounds saved by [`RBFInterpolator::build_evaluator`] or
    /// [`RBFInterpolator::build_grid_evaluator`], before tree padding or coordinate transforms.
    ///
    /// ### Returns
    /// The bounds `[min_0.., max_0..]`, or `None` if no evaluation bounds have been stored.
    pub fn evaluation_extents(&self) -> Option<&[f64]> {
        self.evaluation_extents.as_deref()
    }

    /// Evaluate using the stored evaluator built by [`RBFInterpolator::build_evaluator`].
    ///
    /// This is the fast path for repeated calls. If a `global_trend` is present,
    /// target points are transformed consistently with the stored evaluator.
    ///
    /// ### Panics
    /// - If called before [`RBFInterpolator::build_evaluator`].
    /// - With FMM, if any `target_points` lie **outside** the extents used to build the
    ///   evaluator.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # use faer::Mat;
    /// # let (mut rbfi, targets): (RBFInterpolator, Mat<f64>) = unimplemented!();
    /// rbfi.build_evaluator(None);
    /// let values = rbfi.evaluate_targets(targets.as_ref());
    /// ```
    pub fn evaluate_targets(&mut self, target_points: MatRef<f64>) -> Mat<f64> {
        let target_points = EvaluationTargets::Points(target_points);
        let evaluator = self.evaluator.as_mut().unwrap();

        let evaluator_params = EvaluatorParams {
            evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: false,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Leaves,
        };

        let (interpolated_values, _) =
            _evaluate(evaluator_params).unwrap_or_else(panic_on_fmm_error);

        interpolated_values
    }

    /// Evaluate the interpolant values and gradients using the stored evaluator built by [`RBFInterpolator::build_evaluator`].
    ///
    /// This is the fast path for repeated calls. If a `global_trend` is present,
    /// target points are transformed consistently with the stored evaluator.
    ///
    /// ### Panics
    /// - If called before [`RBFInterpolator::build_evaluator`].
    /// - With FMM, if any `target_points` lie **outside** the extents used to build the
    ///   evaluator.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # use faer::Mat;
    /// # let (mut rbfi, targets): (RBFInterpolator, Mat<f64>) = unimplemented!();
    /// rbfi.build_evaluator(None);
    /// let (values, gradients) = rbfi.evaluate_targets_with_gradients(targets.as_ref());
    /// ```
    pub fn evaluate_targets_with_gradients(
        &mut self,
        target_points: MatRef<f64>,
    ) -> (Mat<f64>, Mat<f64>) {
        let target_points = EvaluationTargets::Points(target_points);
        let evaluator = self.evaluator.as_mut().unwrap();

        let evaluator_params = EvaluatorParams {
            evaluator,
            target_points,
            coefficients: &self.coefficients,
            interpolant_settings: &self.interpolant_settings,
            translation_factor: &self.translation_factor,
            scale_factor: &self.scale_factor,
            evaluate_gradients: true,
            add_nugget: false,
            global_trend: &self.global_trend,
            evaluator_mode: FmmEvaluatorMode::Leaves,
        };

        let (interpolated_values, gradients) =
            _evaluate(evaluator_params).unwrap_or_else(panic_on_fmm_error);

        (interpolated_values, gradients.unwrap())
    }

    /// Build an isosurface using a surface-following, regularised marching tetrahedra algorithm.
    ///
    /// The sampling `resolution` controls sampling lattice density; choose it relative to the
    /// data scale and desired detail. Multiple `isovalues` may be provided; each
    /// produces a separate mesh.
    ///
    /// ### Parameters
    /// - `extents`: evaluation domain `[minx, miny, minz, maxx, maxy, maxz]`.
    /// - `resolution`: grid step in world units.
    /// - `isovalue`: level-set to extract.
    /// - `boundary_closure`: [`BoundaryClosure`] method to use.
    ///
    /// ### Returns
    /// [`Mesh`]
    ///
    /// ### Notes
    /// - Only implemented in 3D.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::{RBFInterpolator, isosurfacing::BoundaryClosure};
    /// # let mut rbfi: RBFInterpolator = unimplemented!();
    /// let extents = vec![0.0, 0.0, 0.0, 100.0, 100.0, 100.0]; // [mins..., maxs...]
    /// let resolution = 2.0;
    /// let iso = 0.0;
    /// let boundary_closure = BoundaryClosure::None;
    /// let mesh = rbfi.build_isosurface(&extents, resolution, iso, boundary_closure);
    /// ```    
    pub fn build_isosurface(
        &mut self,
        extents: &Vec<f64>,
        resolution: f64,
        isovalue: f64,
        boundary_closure: BoundaryClosure,
    ) -> Mesh {
        self.build_isosurfaces(extents, resolution, &[isovalue].into(), boundary_closure)
            .into_iter()
            .next()
            .unwrap()
    }

    /// Convenience wrapper for [`RBFInterpolator::build_isosurface`] that can extract multiple
    /// meshes from a vec of isovalues at once.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::{RBFInterpolator, isosurfacing::BoundaryClosure};
    /// # let mut rbfi: RBFInterpolator = unimplemented!();
    /// let extents = vec![0.0, 0.0, 0.0, 100.0, 100.0, 100.0]; // [mins..., maxs...]
    /// let resolution = 2.0;
    /// let isos = vec![0.0, 1.0];
    /// let boundary_closure = BoundaryClosure::None;
    /// let meshes = rbfi.build_isosurfaces(&extents, resolution, &isos, boundary_closure);
    /// ```
    pub fn build_isosurfaces(
        &mut self,
        extents: &Vec<f64>,
        resolution: f64,
        isovalues: &Vec<f64>,
        boundary_closure: BoundaryClosure,
    ) -> Vec<Mesh> {
        let dimensions = self.points.ncols();
        assert_eq!(dimensions, 3usize, "Only supported for 3D isosurfacing");

        let sampling_transform = self
            .global_trend
            .as_ref()
            .map(|trend| trend.linear_part(dimensions));

        let evaluation_extents = isosurfacing::get_evaluation_extents(
            extents,
            resolution,
            sampling_transform
                .as_ref()
                .map(|transform| transform.as_ref()),
        );

        let evaluator_extents = self._get_evaluator_union_extents(None, Some(&evaluation_extents));

        self.build_evaluator(Some(evaluator_extents));

        let coeffs = &self.coefficients;
        let settings = &self.interpolant_settings;
        let translation = &self.translation_factor;
        let scale = &self.scale_factor;
        let gt = &self.global_trend;

        let evaluator = RefCell::new(self.evaluator.as_mut().unwrap());

        let mut surface_fn = |targets: MatRef<f64>| {
            let mut evaluator = evaluator.borrow_mut();
            let params = EvaluatorParams {
                evaluator: &mut **evaluator,
                target_points: EvaluationTargets::Points(targets),
                coefficients: coeffs,
                interpolant_settings: settings,
                translation_factor: translation,
                scale_factor: scale,
                evaluate_gradients: false,
                add_nugget: false,
                global_trend: gt,
                evaluator_mode: FmmEvaluatorMode::Leaves,
            };
            _evaluate(params).unwrap_or_else(panic_on_fmm_error).0
        };

        let mut gradient_fn = |targets: MatRef<f64>| {
            let mut evaluator = evaluator.borrow_mut();
            let params = EvaluatorParams {
                evaluator: &mut **evaluator,
                target_points: EvaluationTargets::Points(targets),
                coefficients: coeffs,
                interpolant_settings: settings,
                translation_factor: translation,
                scale_factor: scale,
                evaluate_gradients: true,
                add_nugget: false,
                global_trend: gt,
                evaluator_mode: FmmEvaluatorMode::Leaves,
            };
            let (values, gradients) = _evaluate(params).unwrap_or_else(panic_on_fmm_error);
            (values, gradients.unwrap())
        };

        let progress_callback = self
            .progress_callback
            .clone()
            .map(|sink| sink.into_rmt_progress());

        let seed_points = &self.points;

        let mut all_meshes = Vec::new();

        for val in isovalues {
            let mesh = isosurfacing::build_isosurface(
                seed_points.as_mat_ref(),
                extents,
                resolution,
                sampling_transform
                    .as_ref()
                    .map(|transform| transform.as_ref()),
                *val,
                &mut surface_fn,
                Some(&mut gradient_fn),
                ClusterMethod::CurvatureWeighted,
                boundary_closure,
                progress_callback.as_deref(),
            );
            all_meshes.push(mesh);
        }

        all_meshes
    }

    /// Save this interpolator to a **JSON envelope** `{ format, version, model }`.
    ///
    /// The on-disk format is versioned via `JSON_FORMAT_NAME` and `JSON_VERSION`.
    /// Files produced here are intended to be read back with [`RBFInterpolator::load_model`].
    ///
    /// ### Errors
    /// - Returns `ModelIOError::{Create, Serialize, Flush}` on I/O or serialization
    ///   failures.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::RBFInterpolator;
    /// # let rbfi: RBFInterpolator = unimplemented!();
    /// rbfi.save_model("rbf_model.json")?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn save_model<P: AsRef<Path>>(&self, path: P) -> ModelIOResult<()> {
        let path_ref = path.as_ref();
        let file = File::create(path_ref).map_err(|e| ModelIOError::Create {
            path: path_ref.to_path_buf(),
            source: e,
        })?;
        let mut w = BufWriter::new(file);

        let env = JsonEnvelopeRef {
            format: JSON_FORMAT_NAME,
            version: JSON_VERSION,
            model: self,
        };

        serde_json::to_writer_pretty(&mut w, &env).map_err(|e| ModelIOError::Serialize {
            path: path_ref.to_path_buf(),
            source: e,
        })?;
        w.flush().map_err(|e| ModelIOError::Flush {
            path: path_ref.to_path_buf(),
            source: e,
        })?;
        Ok(())
    }

    /// Load an interpolator from a versioned **JSON envelope**, validating format & version.
    ///
    /// If `progress` is `Some`, installs the sink into `self.params.progress_callback`
    /// on the returned model so subsequent long-running operations (solve, surface
    /// extraction, etc.) can report progress.
    ///
    /// ### Validation
    /// - Fails if `format != JSON_FORMAT_NAME` or `version != JSON_VERSION`.
    ///
    /// ### Errors
    /// - Returns `ModelIOError::{Open, Parse, FormatMismatch, VersionMismatch}` as appropriate.
    ///
    /// ### Example
    /// ```no_run
    /// # use ferreus_rbf::{RBFInterpolator, progress::{closure_sink, ProgressMsg}};
    /// let (sink, _listener) = closure_sink(256, |msg: ProgressMsg| { /* handle */ });
    /// let rbfi = RBFInterpolator::load_model("rbf_model.json", Some(sink))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn load_model<P: AsRef<Path>>(
        path: P,
        progress: Option<Arc<dyn ProgressSink>>,
    ) -> ModelIOResult<Self> {
        let path_ref = path.as_ref();

        let file = File::open(path_ref).map_err(|e| ModelIOError::Open {
            path: path_ref.to_path_buf(),
            source: e,
        })?;
        let reader = BufReader::new(file);

        let env: JsonEnvelopeOwned<Self> =
            serde_json::from_reader(reader).map_err(|e| ModelIOError::Parse {
                path: path_ref.to_path_buf(),
                source: e,
            })?;

        // Validate envelope
        if !SUPPORTED_JSON_VERSIONS.contains(&env.version) {
            return Err(ModelIOError::VersionMismatch {
                path: path_ref.to_path_buf(),
                found: env.version,
                expected: JSON_VERSION,
            });
        }

        if env.version != JSON_VERSION {
            return Err(ModelIOError::VersionMismatch {
                path: path_ref.to_path_buf(),
                found: env.version,
                expected: JSON_VERSION,
            });
        }

        let mut model = env.model;
        if let Some(sink) = progress {
            model.progress_callback = Some(sink);
        }
        Ok(model)
    }
}

#[doc(hidden)]
/// Internal: run one evaluation against the selected backend.
///
/// - Adds nugget on the diagonal when `add_nugget = true`.
/// - Adds polynomial (monomial) contribution if a polynomial basis is enabled.
#[inline(always)]
fn _evaluate(evaluator_params: EvaluatorParams) -> Result<(Mat<f64>, Option<Mat<f64>>), FmmError> {
    if let EvaluationTargets::Grid(grid) = evaluator_params.target_points {
        if evaluator_params.global_trend.is_some()
            || matches!(evaluator_params.evaluator, Evaluator::Direct { .. })
        {
            return evaluate_grid_chunks(evaluator_params, grid);
        }
    }
    let transformed_points;
    let eval_targets = match (
        evaluator_params.target_points,
        evaluator_params.global_trend,
    ) {
        (EvaluationTargets::Points(points), Some(gt)) => {
            transformed_points = gt.transform_points(points);
            EvaluationTargets::Points(transformed_points.as_ref())
        }
        (targets, _) => targets,
    };

    let weights = evaluator_params
        .coefficients
        .point_coefficients
        .as_mat_ref();
    let with_gradients = evaluator_params.evaluate_gradients;
    let (mut values, mut gradients) = match evaluator_params.evaluator {
        Evaluator::Direct {
            source_points,
            kernel_params,
            batch_size,
        } => ferreus_rbf_utils::evaluate_direct(
            match eval_targets {
                EvaluationTargets::Points(points) => points,
                _ => unreachable!("direct grids use bounded chunks"),
            },
            source_points.as_mat_ref(),
            weights,
            kernel_params,
            with_gradients,
            *batch_size,
        )?,
        Evaluator::Fmm(tree) => match (evaluator_params.evaluator_mode, with_gradients) {
            (FmmEvaluatorMode::Leaves, false) => (
                match eval_targets {
                    EvaluationTargets::Points(points) => tree.evaluate_leaves(weights, points)?,
                    EvaluationTargets::Grid(grid) => tree.evaluate_grid_leaves(weights, grid)?,
                },
                None,
            ),
            (FmmEvaluatorMode::Full, false) => (
                match eval_targets {
                    EvaluationTargets::Points(points) => tree.evaluate(weights, points)?,
                    EvaluationTargets::Grid(grid) => tree.evaluate_grid(weights, grid)?,
                },
                None,
            ),
            (FmmEvaluatorMode::Leaves, true) => {
                let (values, gradients) = match eval_targets {
                    EvaluationTargets::Points(points) => {
                        tree.evaluate_leaves_with_gradients(weights, points)?
                    }
                    EvaluationTargets::Grid(grid) => {
                        tree.evaluate_grid_leaves_with_gradients(weights, grid)?
                    }
                };
                (values, Some(gradients))
            }
            (FmmEvaluatorMode::Full, true) => {
                let (values, gradients) = match eval_targets {
                    EvaluationTargets::Points(points) => {
                        tree.evaluate_with_gradients(weights, points)?
                    }
                    EvaluationTargets::Grid(grid) => {
                        tree.evaluate_grid_with_gradients(weights, grid)?
                    }
                };
                (values, Some(gradients))
            }
        },
    };

    if let (Some(gt), Some(grads)) = (evaluator_params.global_trend, gradients.as_mut()) {
        apply_global_trend_to_gradients(
            grads,
            gt,
            evaluator_params.target_points.dimensions(),
            evaluator_params.coefficients.point_coefficients.ncols(),
        );
    }

    if evaluator_params.add_nugget {
        values
            .row_iter_mut()
            .zip(evaluator_params.coefficients.point_coefficients.row_iter())
            .for_each(|(mut a, b)| a += &b * evaluator_params.interpolant_settings.nugget);
    }

    if evaluator_params.interpolant_settings.basis_size != 0 {
        match evaluator_params.target_points {
            EvaluationTargets::Points(points) => add_polynomial_terms(
                &evaluator_params,
                points,
                0,
                &mut values,
                gradients.as_mut(),
            ),
            EvaluationTargets::Grid(grid) => {
                let chunk_size = evaluator_chunk_size(evaluator_params.evaluator);
                for start in (0..grid.point_count()).step_by(chunk_size) {
                    let count = (grid.point_count() - start).min(chunk_size);
                    let points = grid.points(start, count);
                    add_polynomial_terms(
                        &evaluator_params,
                        points.as_ref(),
                        start,
                        &mut values,
                        gradients.as_mut(),
                    );
                }
            }
        }
    }
    Ok((values, gradients))
}

fn evaluator_chunk_size(evaluator: &Evaluator) -> usize {
    match evaluator {
        Evaluator::Direct { batch_size, .. } => (*batch_size).max(1),
        Evaluator::Fmm(tree) => tree.target_chunk_size().max(1),
    }
}

/// Preserve the existing transform/direct evaluator using bounded world-grid chunks.
fn evaluate_grid_chunks(
    mut params: EvaluatorParams,
    grid: &ferreus_bbfmm::TargetGrid,
) -> Result<(Mat<f64>, Option<Mat<f64>>), FmmError> {
    if matches!(params.evaluator_mode, FmmEvaluatorMode::Full) {
        if let Evaluator::Fmm(tree) = &mut params.evaluator {
            tree.set_local_coefficients();
        }
    }
    let chunk_size = evaluator_chunk_size(params.evaluator);
    let nrhs = params.coefficients.point_coefficients.ncols();
    let mut values = Mat::<f64>::zeros(grid.point_count(), nrhs);
    let mut gradients = params
        .evaluate_gradients
        .then(|| Mat::<f64>::zeros(grid.point_count(), nrhs * grid.dimensions()));
    for start in (0..grid.point_count()).step_by(chunk_size) {
        let count = (grid.point_count() - start).min(chunk_size);
        let points = grid.points(start, count);
        let (chunk_values, chunk_gradients) = _evaluate(EvaluatorParams {
            evaluator: &mut *params.evaluator,
            target_points: EvaluationTargets::Points(points.as_ref()),
            coefficients: params.coefficients,
            interpolant_settings: params.interpolant_settings,
            translation_factor: params.translation_factor,
            scale_factor: params.scale_factor,
            evaluate_gradients: params.evaluate_gradients,
            add_nugget: false,
            global_trend: params.global_trend,
            evaluator_mode: FmmEvaluatorMode::Leaves,
        })?;
        values
            .as_mut()
            .subrows_mut(start, count)
            .copy_from(chunk_values.as_ref());
        if let (Some(output), Some(chunk)) = (gradients.as_mut(), chunk_gradients) {
            output
                .as_mut()
                .subrows_mut(start, count)
                .copy_from(chunk.as_ref());
        }
    }
    Ok((values, gradients))
}

fn add_polynomial_terms(
    params: &EvaluatorParams,
    points: MatRef<f64>,
    start: usize,
    values: &mut Mat<f64>,
    gradients: Option<&mut Mat<f64>>,
) {
    let settings = params.interpolant_settings;
    let coefficients = params.coefficients.poly_coefficients.as_ref().unwrap();
    let polynomial = polynomials::evaluate_monomials(
        points,
        &settings.polynomial_degree,
        &settings.basis_size,
        params.translation_factor,
        params.scale_factor,
    ) * coefficients;
    for j in 0..values.ncols() {
        for i in 0..points.nrows() {
            values[(start + i, j)] += polynomial[(i, j)];
        }
    }
    if let Some(output) = gradients {
        let polynomial = polynomials::evaluate_monomial_gradients(
            points,
            coefficients,
            settings.polynomial_degree,
            params.translation_factor,
            params.scale_factor,
        );
        for j in 0..output.ncols() {
            for i in 0..points.nrows() {
                output[(start + i, j)] += polynomial[(i, j)];
            }
        }
    }
}

fn apply_global_trend_to_gradients(
    gradients: &mut Mat<f64>,
    gt: &GlobalTrendTransform,
    dims: usize,
    nrhs: usize,
) {
    // x' = x * B + b  =>  ∇_x f = ∇_{x'} f * B^T (row-vector gradients).
    let bt = gt.linear_part(dims).transpose().to_owned();

    for i in 0..gradients.nrows() {
        for rhs in 0..nrhs {
            let base = rhs * dims;
            let mut tmp = [0.0_f64; 3];
            for d in 0..dims {
                tmp[d] = gradients[(i, base + d)];
            }

            for k in 0..dims {
                let mut acc = 0.0;
                for j in 0..dims {
                    acc += tmp[j] * bt[(j, k)];
                }
                gradients[(i, base + k)] = acc;
            }
        }
    }
}

fn get_center(points: &Mat<f64>) -> Row<f64> {
    points
        .col_iter()
        .map(|col| col.sum() / points.nrows() as f64)
        .collect()
}

fn bounding_box_corners(mins: &[f64], maxs: &[f64]) -> Mat<f64> {
    let dims = mins.len();
    let n = 1 << dims;
    Mat::from_fn(
        n,
        dims,
        |i, j| {
            if (i >> j) & 1 == 0 { mins[j] } else { maxs[j] }
        },
    )
}

/// Merge two extent vectors `[min0, …, min{D-1}, max0, …, max{D-1}]` into their union.
#[inline]
fn union_extents(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len(), "extent vectors must have same length");
    assert!(
        a.len() % 2 == 0,
        "extent vector length must be even (mins then maxs)"
    );

    let d = a.len() / 2;
    let (a_min, a_max) = a.split_at(d);
    let (b_min, b_max) = b.split_at(d);

    let mins: Vec<f64> = a_min.iter().zip(b_min).map(|(x, y)| x.min(*y)).collect();
    let maxs: Vec<f64> = a_max.iter().zip(b_max).map(|(x, y)| x.max(*y)).collect();

    mins.into_iter().chain(maxs.into_iter()).collect()
}

pub(crate) fn fast_matrix_vector_product(
    fmm_tree: &mut FmmTree,
    weights: MatRef<f64>,
    basis_size: &usize,
    target_indices: Option<&Vec<usize>>,
    polynomial_matrix: &Option<Mat<f64>>,
    nugget: &f64,
) -> Mat<f64> {
    let mut result: Mat<f64> = Mat::zeros(weights.nrows(), 1);

    let weights_len = weights.nrows() - *basis_size;

    let evaluation_indices: Vec<usize>;
    if target_indices.is_none() {
        evaluation_indices = (0..weights_len).collect();
    } else {
        evaluation_indices = target_indices.unwrap().clone();
    }

    fmm_tree.set_weights(weights.as_mat_ref());

    let target_points = ferreus_rbf_utils::select_mat_rows(
        fmm_tree.source_points().as_mat_ref(),
        &evaluation_indices,
    );

    let target_values = fmm_tree
        .evaluate(weights, target_points.as_mat_ref())
        .unwrap_or_else(panic_on_fmm_error);

    evaluation_indices
        .iter()
        .enumerate()
        .for_each(|(fmm_idx, result_idx)| {
            result[(*result_idx, 0)] = *target_values.get(fmm_idx, 0);
            result[(*result_idx, 0)] += weights.get(*result_idx, 0) * nugget;
            if polynomial_matrix.is_some() {
                result[(*result_idx, 0)] += &polynomial_matrix.as_ref().unwrap().row(*result_idx)
                    * &weights.subrows(weights_len, *basis_size).col(0);
            }
        });

    result
}

/// Fraction of the fitting tolerance allowed for the measured error of the fitting matvec.
const FITTING_MATVEC_ERROR_FRACTION: f64 = 0.1;

/// Number of rows at which the error of the fitting matvec is measured.
const FITTING_ORDER_SAMPLES: usize = 300;

/// Range of interpolation orders considered when choosing the fitting order, matching
/// the range `ferreus_bbfmm` chooses from.
const FITTING_ORDERS: std::ops::RangeInclusive<usize> = 2..=16;

/// Smallest drop in order, from one that already meets the target, worth rebuilding the
/// tree for: one order saves little per matvec and costs a rebuild and another matvec.
const MIN_FITTING_ORDER_DROP: usize = 2;

/// Outcome of [`select_fitting_order`].
struct FittingOrderSelection {
    /// Interpolation order of the tree left in the solver.
    order: usize,
    /// Largest sampled error of that tree's matvec on the starting weights.
    error: f64,
    /// Products of the starting weights with that tree's system matrix.
    products: Vec<Mat<f64>>,
}

/// Chooses the interpolation order of the fitting FMM from its measured error, and leaves
/// a tree of that order in `solver`.
///
/// The matvec on the starting weights (one preconditioner application to each right-hand
/// side) is compared with direct, compensated sums at a sample of rows. Its error tracks
/// the error on the converged weights closely, because the starting weights are the first
/// FGMRES direction and dominate the solution. The kernel's interpolation error,
/// [`FmmTree::interpolation_error_for_order`], predicts how the measured error changes with
/// the order, which gives the lowest order expected to meet `target`. A higher order is
/// built and measured, and kept only if it meets `target` or at least halves the error. A
/// lower order is tried only when the first tree already meets `target` and it is at
/// least [`MIN_FITTING_ORDER_DROP`] lower, and it is kept only if it meets `target` as
/// well. While the error is still above `target`, the order is raised one step at a time
/// as long as each step at least halves it: a kernel with a kink, such as a range or a
/// compact support, stops improving with the order.
#[allow(clippy::too_many_arguments)]
fn select_fitting_order(
    solver: &IterativeSolver,
    points: MatRef<f64>,
    kernel_params: KernelParams,
    batch_size: usize,
    starting_weights: &[Mat<f64>],
    starting_products: Vec<Mat<f64>>,
    initial_order: usize,
    target: f64,
    build_tree: &dyn Fn(usize) -> FmmTree,
    extents: &[f64],
) -> FittingOrderSelection {
    let num_points = points.nrows();
    let basis_size = solver.interpolant_settings.basis_size;
    let nugget = solver.interpolant_settings.nugget;

    let num_samples = FITTING_ORDER_SAMPLES.min(num_points);
    let rows: Vec<usize> = (0..num_samples)
        .map(|k| k * num_points / num_samples)
        .collect();
    let sample_points = ferreus_rbf_utils::select_mat_rows(points, &rows);

    // The exact system matrix rows at the samples, applied to each starting weight vector.
    let exact: Vec<Vec<f64>> = starting_weights
        .iter()
        .map(|weights| {
            let (kernel_sums, _) = ferreus_rbf_utils::evaluate_direct(
                sample_points.as_ref(),
                points,
                weights.subrows(0, num_points),
                &kernel_params,
                false,
                batch_size,
            )
            .unwrap_or_else(panic_on_fmm_error);

            rows.iter()
                .enumerate()
                .map(|(k, &row)| {
                    let mut value = kernel_sums[(k, 0)] + weights[(row, 0)] * nugget;
                    if let Some(monomials) = &solver.monomial_matrix {
                        value += monomials.row(row) * weights.subrows(num_points, basis_size).col(0);
                    }
                    value
                })
                .collect()
        })
        .collect();

    let measure = |products: &[Mat<f64>]| -> f64 {
        products
            .iter()
            .zip(&exact)
            .flat_map(|(product, exact)| {
                rows.iter()
                    .zip(exact)
                    .map(move |(&row, value)| (product[(row, 0)] - value).abs())
            })
            .fold(0.0, f64::max)
    };

    let rebuild = |order: usize| -> (FmmTree, Vec<Mat<f64>>) {
        let previous = std::mem::replace(&mut *solver.fmm_tree.lock().unwrap(), build_tree(order));
        let products = starting_weights
            .iter()
            .map(|weights| solver.matvec(weights.as_ref()))
            .collect();
        (previous, products)
    };

    // Builds and measures a higher order, and keeps it only if it meets `target` or at
    // least halves the error; otherwise the previous tree is restored. A kernel with a
    // kink, such as a range or a compact support, stops improving with the order, and
    // rounding in the weights can set an error floor that a higher order does not lower.
    let raise = |new_order: usize, order: &mut usize, products: &mut Vec<Mat<f64>>, error: &mut f64| {
        let (previous_tree, new_products) = rebuild(new_order);
        let new_error = measure(&new_products);
        if new_error <= target || new_error <= 0.5 * *error {
            *order = new_order;
            *products = new_products;
            *error = new_error;
            true
        } else {
            *solver.fmm_tree.lock().unwrap() = previous_tree;
            false
        }
    };

    let mut order = initial_order;
    let mut products = starting_products;
    let mut error = measure(&products);

    // Predict the order from the kernel's error ratio between orders.
    let kernel_error = |order: usize| {
        FmmTree::interpolation_error_for_order(kernel_params, order, extents)
    };
    let initial_kernel_error = kernel_error(initial_order);
    if error.is_finite() && initial_kernel_error > 0.0 && initial_kernel_error.is_finite() {
        let predicted = FITTING_ORDERS
            .clone()
            .find(|&p| error * kernel_error(p) / initial_kernel_error <= target)
            .unwrap_or(*FITTING_ORDERS.end());

        if predicted > order && !raise(predicted, &mut order, &mut products, &mut error) {
            // The higher order did not help: the error is not set by the order.
            return FittingOrderSelection {
                order,
                error,
                products,
            };
        } else if error <= target && predicted + MIN_FITTING_ORDER_DROP <= order {
            // The current tree already meets the target, so a lower order is only worth a
            // rebuild when it saves enough, and the current tree is kept if it falls short.
            let (current_tree, new_products) = rebuild(predicted);
            let new_error = measure(&new_products);
            if new_error <= target {
                order = predicted;
                products = new_products;
                error = new_error;
            } else {
                *solver.fmm_tree.lock().unwrap() = current_tree;
            }
        }
    }

    // Raise the order while the error is above the target and each step pays off.
    while error > target
        && order < *FITTING_ORDERS.end()
        && raise(order + 1, &mut order, &mut products, &mut error)
    {}

    FittingOrderSelection {
        order,
        error,
        products,
    }
}

/// Estimate a duplicate cutoff distance for this kernel to keep the
/// augmented QTAQ RBF system strictly positive definite.
///
/// Some kernels have near-zero behaviour that can introduce numerical
/// noise and break SPD if the cutoff tolerance is too small. This function
/// probes the kernel response near r = 0 and scales the cutoff so that
/// |φ(r) - φ(0)| rises above machine epsilon relative to φ(h_ref).
///
/// Returns: cutoff distance in [0, h_ref], suitable as a minimum spacing
/// when removing duplicate/near-duplicate points.
fn duplicate_cutoff_distance(h_ref: f64, interpolant_settings: &InterpolantSettings) -> f64 {
    let kparams: KernelParams = interpolant_settings.clone().into();

    let phi = |r: f64| ferreus_rbf_utils::kernel_phi(r, &kparams);

    let phi0 = phi(0.0);
    let target = f64::EPSILON * (phi(h_ref) - phi0).abs();

    // True once the kernel separates a pair at distance t * h_ref from a coincident pair.
    let distinguishable = |t: f64| (phi(t * h_ref) - phi0).abs() > target;

    if !(h_ref > 0.0) || !distinguishable(1.0) {
        return h_ref;
    }

    // Search in fractions of h_ref so the cutoff is independent of the units. Scan up
    // in powers of two for the first distinguishable distance: taking the first crossing
    // matters for kernels such as the thin plate spline, which return to zero at r = 1.
    let mut hi = f64::MIN_POSITIVE;
    while hi < 1.0 && !distinguishable(hi) {
        hi *= 2.0;
    }
    let mut hi = hi.min(1.0);
    let mut lo = hi * 0.5;
    if distinguishable(lo) {
        return 0.0;
    }

    // Bisect to a relative precision of about 1e-6.
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if distinguishable(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    lo * h_ref
}

/// Remove duplicate or near-duplicate points to ensure the QTAQ RBF systems
/// remain strictly positive definite.
///
/// This function computes a kernel-dependent cutoff tolerance (via
/// [`duplicate_cutoff_distance`]) based on the spatial extent of the data.
/// Points closer than this tolerance are considered indistinguishable by
/// the kernel and can cause rank-deficiency, stalled convergence, or solver
/// breakdown.  
///
/// An R-tree with infinity-norm distance is used to group points within the
/// cutoff radius; only the first point in each group is kept.
///
/// Returns: indices of unique points to keep.
fn remove_duplicates(
    points: MatRef<f64>,
    interpolant_settings: &InterpolantSettings,
) -> Vec<usize> {
    let dims = points.ncols();
    let extents = ferreus_rbf_utils::get_pointarray_extents(points);
    let mins = &extents[..dims];
    let maxs = &extents[dims..];
    let max_length = maxs
        .iter()
        .zip(mins.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(f64::NEG_INFINITY, f64::max);

    let scaled_tolerance = duplicate_cutoff_distance(max_length, &interpolant_settings);

    let point_indices: Vec<usize> = (0..points.nrows()).collect();

    let rtree = crate::rtree::build_nd_point_rtree(dims, points, &point_indices);

    let mut visited = HashSet::new();
    let mut unique_points = Vec::new();

    for (i, point) in points.row_iter().enumerate() {
        if visited.contains(&i) {
            continue;
        }

        let target: Vec<f64> = point.iter().copied().collect();
        let neighbours = rtree.within_distance_inf(&target, scaled_tolerance);

        if !visited.contains(&i) {
            unique_points.push(i);
            visited.extend(neighbours);
        }
    }

    unique_points
}

const JSON_FORMAT_NAME: &str = "ferreus_rbf.json";
const JSON_VERSION: u32 = 2;
const SUPPORTED_JSON_VERSIONS: &[u32] = &[1, 2];

/// Borrowing envelope for SAVE (no clone of the model).
#[derive(Serialize)]
struct JsonEnvelopeRef<'a, T: ?Sized> {
    format: &'static str,
    version: u32,
    #[serde(flatten)]
    model: &'a T,
}

/// Owning envelope for LOAD (generic over the concrete model).
#[derive(Serialize, Deserialize)]
struct JsonEnvelopeOwned<T> {
    format: String,
    version: u32,
    #[serde(flatten)]
    model: T,
}

type ModelIOResult<T> = std::result::Result<T, ModelIOError>;

/// Errors that can occur when saving or loading an [`RBFInterpolator`] model.
///
/// This is the error type returned by [`RBFInterpolator::save_model`] and
/// [`RBFInterpolator::load_model`], wrapping lower-level I/O and JSON
/// serialization issues as well as format/version validation failures.
#[derive(Debug)]
pub enum ModelIOError {
    /// Failed to create the target file before writing a model.
    Create { path: PathBuf, source: io::Error },
    /// Failed to open an existing model file for reading.
    Open { path: PathBuf, source: io::Error },
    /// Low-level write error while streaming the model to disk.
    Write { path: PathBuf, source: io::Error },
    /// Failed to flush buffered output when finishing a write.
    Flush { path: PathBuf, source: io::Error },
    /// Error serializing the in-memory model to JSON.
    Serialize {
        path: PathBuf,
        source: serde_json::Error,
    },
    /// Error parsing JSON when reading a model from disk.
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    /// The JSON `format` field does not match the expected model format.
    FormatMismatch {
        path: PathBuf,
        found: String,
        expected: &'static str,
    },
    /// The JSON `version` field does not match the supported version.
    VersionMismatch {
        path: PathBuf,
        found: u32,
        expected: u32,
    },
}

impl fmt::Display for ModelIOError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelIOError::Create { path, source } => {
                write!(f, "creating {}: {}", path.display(), source)
            }
            ModelIOError::Open { path, source } => {
                write!(f, "opening {}: {}", path.display(), source)
            }
            ModelIOError::Write { path, source } => {
                write!(f, "writing {}: {}", path.display(), source)
            }
            ModelIOError::Flush { path, source } => {
                write!(f, "flushing {}: {}", path.display(), source)
            }
            ModelIOError::Serialize { path, source } => {
                write!(f, "serializing JSON to {}: {}", path.display(), source)
            }
            ModelIOError::Parse { path, source } => {
                write!(f, "parsing JSON in {}: {}", path.display(), source)
            }
            ModelIOError::FormatMismatch {
                path,
                found,
                expected,
            } => write!(
                f,
                "unsupported format {:?} (expected {:?}) in {}",
                found,
                expected,
                path.display()
            ),
            ModelIOError::VersionMismatch {
                path,
                found,
                expected,
            } => write!(
                f,
                "unsupported version {} (expected {}) in {}",
                found,
                expected,
                path.display()
            ),
        }
    }
}

impl Error for ModelIOError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            ModelIOError::Create { source, .. }
            | ModelIOError::Open { source, .. }
            | ModelIOError::Write { source, .. }
            | ModelIOError::Flush { source, .. } => Some(source),
            ModelIOError::Serialize { source, .. } | ModelIOError::Parse { source, .. } => {
                Some(source)
            }
            ModelIOError::FormatMismatch { .. } | ModelIOError::VersionMismatch { .. } => None,
        }
    }
}

#[cfg(test)]
mod serialization_tests {
    use super::*;
    use crate::interpolant_config::RBFKernelType;
    use faer::mat;

    #[test]
    fn save_and_load_model_round_trips_matrix_fields() {
        let points = mat![[0.0], [1.0], [2.0]];
        let point_values = mat![[1.0], [2.0], [3.0]];
        let settings = InterpolantSettings::builder(RBFKernelType::Linear).build();
        let path = std::env::temp_dir().join(format!(
            "ferreus_rbf_round_trip_{}.json",
            std::process::id()
        ));

        let rbfi = RBFInterpolator::builder(points, point_values, settings).build();
        rbfi.save_model(&path).unwrap();

        let loaded = RBFInterpolator::load_model(&path, None).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.points.nrows(), rbfi.points.nrows());
        assert_eq!(loaded.points.ncols(), rbfi.points.ncols());
        assert_eq!(loaded.point_values.nrows(), rbfi.point_values.nrows());
        assert_eq!(loaded.point_values.ncols(), rbfi.point_values.ncols());
        assert_eq!(
            loaded.coefficients.point_coefficients.nrows(),
            rbfi.coefficients.point_coefficients.nrows()
        );
        assert_eq!(
            loaded.coefficients.point_coefficients.ncols(),
            rbfi.coefficients.point_coefficients.ncols()
        );

        for i in 0..rbfi.points.nrows() {
            for j in 0..rbfi.points.ncols() {
                assert_eq!(loaded.points[(i, j)], rbfi.points[(i, j)]);
            }
        }

        for i in 0..rbfi.point_values.nrows() {
            for j in 0..rbfi.point_values.ncols() {
                assert_eq!(loaded.point_values[(i, j)], rbfi.point_values[(i, j)]);
            }
        }
    }
}

#[cfg(test)]
mod duplicate_cutoff_tests {
    use super::*;
    use crate::interpolant_config::RBFKernelType;

    fn cutoff(kernel: RBFKernelType, extent: f64) -> f64 {
        let mut settings = InterpolantSettings::builder(kernel).build();
        settings.set_basis_size(&3);
        duplicate_cutoff_distance(extent, &settings)
    }

    #[test]
    fn cutoff_is_positive_and_follows_kernel_growth() {
        // |phi(r) - phi(0)| = eps * |phi(h) - phi(0)| gives r = h * eps^(1/k) for r^k.
        for (kernel, degree) in [(RBFKernelType::Linear, 1.0), (RBFKernelType::Cubic, 3.0)] {
            let expected = 1000.0 * f64::EPSILON.powf(1.0 / degree);
            let got = cutoff(kernel, 1000.0);
            assert!(got > 0.0, "{kernel:?}: cutoff is zero");
            assert!((got / expected - 1.0).abs() < 1e-3, "{kernel:?}: {got} vs {expected}");
        }
    }

    #[test]
    fn cutoff_is_independent_of_units_for_homogeneous_kernels() {
        for kernel in [RBFKernelType::Linear, RBFKernelType::Cubic] {
            let metres = cutoff(kernel, 835.0);
            let kilometres = cutoff(kernel, 0.835);
            assert!(
                (kilometres * 1000.0 / metres - 1.0).abs() < 1e-3,
                "{kernel:?}: {metres} m vs {kilometres} km"
            );
        }
    }

    #[test]
    fn thin_plate_cutoff_takes_the_first_crossing() {
        // The thin plate spline returns to zero at r = 1, so the cutoff must stay
        // well below 1 for a large extent.
        let got = cutoff(RBFKernelType::ThinPlateSpline, 835.0);
        assert!(got > 0.0 && got < 1e-3, "{got}");
    }
}
