/////////////////////////////////////////////////////////////////////////////////////////////
//
// Implements the core Black Box Fast Multipole Method (BBFMM) tree and evaluation routines.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use crate::{
    EvaluationTargets, TargetGrid, chebyshev, linear_tree, morton,
    traits::{Homogeneity, KernelFunction},
    utils,
};
use faer::mat::AsMatRef;
use faer::{Mat, MatRef, Scale};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::{self, Debug};
use std::sync::Arc;

/// Errors that can occur during FMM tree operations.
#[derive(Debug)]
pub enum FmmError {
    /// A target point could not be assigned to any cell in the tree
    /// because it lies outside the tree extents.
    PointOutsideTree {
        point_index: usize,
    },

    /// Gradient evaluation was requested but the kernel does not provide a gradient implementation.
    KernelDoesNotSupportGradients,

    /// Gradient weights were given but the kernel does not provide a Hessian implementation.
    KernelDoesNotSupportHessians,

    InvalidTargets(&'static str),
}

impl fmt::Display for FmmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FmmError::PointOutsideTree { point_index } => write!(
                f,
                "FMM evaluation failed: target point at row {} lies outside the tree extents",
                point_index
            ),
            FmmError::KernelDoesNotSupportGradients => write!(
                f,
                "FMM evaluation failed: gradient evaluation requested but kernel does not support gradients"
            ),
            FmmError::KernelDoesNotSupportHessians => write!(
                f,
                "FMM evaluation failed: gradient weights were given but kernel does not support Hessians"
            ),
            FmmError::InvalidTargets(reason) => {
                write!(f, "Invalid evaluation targets: {reason}")
            }
        }
    }
}

impl std::error::Error for FmmError {}

/// Supported spatial dimensions for the `FmmTree`.
///
/// Each dimension corresponds to a specific type of tree:
/// - `One` (1D): Binary tree  
/// - `Two` (2D): Quadtree  
/// - `Three` (3D): Octree
#[derive(Debug, Copy, Clone)]
pub enum Dimensions {
    One = 1,
    Two = 2,
    Three = 3,
}

/// Returns the interpolation order that [`FmmTree::new`] chooses for `accuracy`.
///
/// # Arguments
/// * `kernel`: Kernel function used for evaluating interactions.
/// * `accuracy`: Accuracy of the far-field approximation.
/// * `extents`: Bounding box `[mins..., maxs...]` of the tree.
pub fn interpolation_order_for_accuracy<K: KernelFunction + Sync>(
    kernel: &K,
    accuracy: f64,
    extents: &[f64],
) -> usize {
    let (_, radius) = morton::calculate_tree_center_and_radius(&extents.to_vec());
    chebyshev::interpolation_order_for_accuracy(kernel, accuracy, extents.len() / 2, radius)
}

/// Returns the maximum far-field approximation error of `kernel` at `order` for the
/// closest well-separated cell pair, over the levels the order search checks.
///
/// Use ratios of this value at two orders to estimate how a measured evaluation error
/// changes with the order; the value itself bounds the kernel error, not the error of a
/// weighted sum.
///
/// # Arguments
/// * `kernel`: Kernel function used for evaluating interactions.
/// * `order`: Interpolation order (number of Chebyshev nodes per dimension).
/// * `extents`: Bounding box `[mins..., maxs...]` of the tree.
pub fn interpolation_error_for_order<K: KernelFunction + Sync>(
    kernel: &K,
    order: usize,
    extents: &[f64],
) -> f64 {
    let (_, radius) = morton::calculate_tree_center_and_radius(&extents.to_vec());
    chebyshev::interpolation_error_for_order(kernel, order, extents.len() / 2, radius)
}

/// Supported M2L operator compression methods.
#[derive(Debug, Copy, Clone)]
pub enum M2LCompressionType {
    /// No compression is applied.
    None,

    /// A truncated Singular Value Decompositio (SVD) is
    /// performed on the M2L operators.
    SVD,

    /// Adaptive cross approximation (ACA), followed by SVD recompression
    /// is performed on the M2L operators.
    ACA,
}

/// Optional parameters for tuning the FMM performance.
#[derive(Debug, Copy, Clone)]
pub struct FmmParams {
    /// Maximum number of points per cell before it must be subdivided.
    /// When FmmParams is not provided the default value is 256.
    pub max_points_per_cell: usize,

    /// The type of compression to apply to the M2L operators.
    /// When FmmParams is not provided the default value is ACA.
    pub compression_type: M2LCompressionType,

    /// Number of target points to evaluate in each chunk.
    /// When FmmParams is not provided the default value is 1024.
    pub eval_chunk_size: usize,

    /// Interpolation order (Chebyshev nodes per dimension) to use instead of the one
    /// chosen from the accuracy. When FmmParams is not provided the default value is
    /// `None`, which chooses the order from the accuracy.
    pub interpolation_order: Option<usize>,
}

impl FmmParams {
    pub fn new_defaults() -> Self {
        Self {
            max_points_per_cell: 256,
            compression_type: M2LCompressionType::ACA,
            eval_chunk_size: 1024,
            interpolation_order: None,
        }
    }
}

#[derive(Debug)]
pub enum LeafTargetIndices {
    Points(Vec<usize>),
    Grid {
        ranges: Vec<std::ops::Range<usize>>,
        count: usize,
    },
}

impl LeafTargetIndices {
    fn len(&self) -> usize {
        match self {
            Self::Points(indices) => indices.len(),
            Self::Grid { count, .. } => *count,
        }
    }

    /// Resolve a leaf-local ordinal to a global target index.
    fn target_index(&self, ordinal: usize, targets: EvaluationTargets<'_>) -> usize {
        match self {
            Self::Points(indices) => indices[ordinal],
            Self::Grid { ranges, .. } => match targets {
                EvaluationTargets::Grid(grid) => grid.target_index_in_ranges(ranges, ordinal),
                EvaluationTargets::Points(_) => {
                    unreachable!("grid leaf ranges require grid targets")
                }
            },
        }
    }

    /// Borrow a range of point indices; generate grid indices for the range.
    fn chunk<'a>(
        &'a self,
        range: std::ops::Range<usize>,
        targets: EvaluationTargets<'_>,
    ) -> std::borrow::Cow<'a, [usize]> {
        match self {
            Self::Points(indices) => std::borrow::Cow::Borrowed(&indices[range]),
            Self::Grid { .. } => std::borrow::Cow::Owned(
                range
                    .map(|ordinal| self.target_index(ordinal, targets))
                    .collect(),
            ),
        }
    }
}

/// Largest number of elements in the matrices that transfer a chunk of the points of a
/// leaf to its multipole coefficients, which each worker holds while it works on a leaf.
const P2M_TRANSFER_ELEMENTS: usize = 1 << 21;

/// Represents the tree and interaction lists used in the Fast Multipole Method (FMM).
///
/// Contains Morton-encoded spatial cells, their hierarchical relationships, and mappings for
/// source/target points and interaction lists used in FMM evaluations.
#[derive(Debug)]
pub struct TreeLists {
    /// All Morton codes in the tree (leaf and non-leaf cells).
    pub tree: HashSet<u64>,

    /// Morton codes for all leaf cells.
    pub leaves: HashSet<u64>,

    /// Mapping from each cell to its children.
    pub children: HashMap<u64, Vec<u64>>,

    /// Mapping from each leaf cell to adjacent leaf cells (P2P), sorted by Morton code.
    pub u_lists: HashMap<u64, Vec<u64>>,

    /// Mapping from each cell to non-adjacent children of parent's colleagues (M2L), sorted by
    /// Morton code.
    pub v_lists: HashMap<u64, Vec<u64>>,

    /// For a piecewise kernel, mapping from each leaf cell to the source leaf cells whose
    /// points get the kernel's correction summed directly (P2P), sorted by Morton code:
    /// descendants of a v_list pair that the kernel's breakpoint cuts which are still cut.
    pub s_lists: HashMap<u64, Vec<u64>>,

    /// For a piecewise kernel, mapping from each cell to the source cells that lie wholly
    /// within the kernel's breakpoint of it and whose correction is translated with an
    /// operator (M2L), sorted by Morton code. The two cells may be on different levels.
    pub c_lists: HashMap<u64, Vec<u64>>,

    /// Maps tree level to Morton codes at that level.
    pub level_cells_map: HashMap<u64, Vec<u64>>,

    /// Maps Morton code to global index.
    pub key_to_index_map: HashMap<u64, usize>,

    /// Maps source-containing cells to packed multipole indices.
    pub source_key_to_index_map: HashMap<u64, usize>,

    /// Maps leaf cells to source point indices they contain.
    pub leaf_source_indices: HashMap<u64, Vec<usize>>,

    /// Maps leaf cells to target point indices they contain.
    pub leaf_target_indices: HashMap<u64, LeafTargetIndices>,
}

/// Stores precomputed operators and metadata used for fast kernel approximations in the FMM.
///
/// Includes node locations, polynomial interpolation nodes, transfer matrices, and compressed
/// low-rank representations (via ACA and truncated SVD) for M2L interactions.
#[derive(Debug)]
pub struct PrecomputeOperators {
    /// Total number of interpolation nodes in all dimensions (n^d).
    pub num_nodes_nd: usize,

    /// Subset of nodes used for polynomial projection and evaluation.
    pub polynomial_nodes: Mat<f64>,

    /// One-dimensional child-to-parent M2M transfer operators.
    ///
    /// The lower and upper child operators are stored as adjacent p × p
    /// column blocks in a p × 2p matrix: [lower | upper]
    pub m2m_transfer_operators: Mat<f64>,

    /// Left factors from SVD compression of M2L interaction matrices, indexed by level and source/target offsets.
    pub u: HashMap<usize, HashMap<usize, Mat<f64>>>,

    /// Right factors from SVD compression of M2L interaction matrices, indexed by level and source/target offsets.
    pub vt: HashMap<usize, HashMap<usize, Mat<f64>>>,

    /// Left and right factors of the operators of a piecewise kernel's correction, for
    /// the c_lists. An operator that is negligible is not stored.
    pub correction_operators: HashMap<chebyshev::CorrectionKey, (Mat<f64>, Mat<f64>)>,

    /// Permutation indices applied during M2L reordering.
    pub permutation_indices: Vec<Vec<usize>>,

    /// Inverse permutations to restore original ordering.
    pub inverse_permutations: Vec<Vec<usize>>,

    /// Lookup indices that map the M2L vector to the required permutation indices for the relevant reference vector.
    pub permutation_lookups: Vec<usize>,

    /// Lookup indices that map M2L vector to reference vector.
    pub reference_vector_lookups: Vec<usize>,

    /// For a homogeneous kernel, how the operators of the reference level in `u` and `vt`
    /// are scaled to the other levels. `None` when every level has its own operators.
    pub m2l_scaling: Option<M2LScaling>,
}

/// Scaling of the M2L operators of a homogeneous kernel between tree levels.
///
/// A cell at `level` is `λ = 2^(reference_level - level)` times the size of a cell at the
/// reference level, so its operator is `λ^k K_ref`, plus `λ^k ln(λ) R` for a
/// log-homogeneous kernel, where `R` is the `r^k` operator. The factors of `R` are stored
/// after those of `K_ref`: `u = [U | U_R]` and `vt = [Vt ; Vt_R]`.
#[derive(Debug)]
pub struct M2LScaling {
    /// How the kernel scales with distance.
    pub homogeneity: Homogeneity,

    /// The level whose operators are stored.
    pub reference_level: usize,

    /// Rank of the `r^k` factors appended to each reference vector's operator, for a
    /// log-homogeneous kernel. Empty for a homogeneous kernel.
    pub log_ranks: HashMap<usize, usize>,
}

impl M2LScaling {
    /// Factors `(λ^k, λ^k ln λ)` that map the reference operators to `level`.
    pub fn factors(&self, level: usize) -> (f64, f64) {
        let lambda = 2f64.powi(self.reference_level as i32 - level as i32);
        match self.homogeneity {
            Homogeneity::Homogeneous { degree } => (lambda.powi(degree), 0.0),
            Homogeneity::LogHomogeneous { degree } => {
                let scale = lambda.powi(degree);
                (scale, scale * lambda.ln())
            }
        }
    }
}

/// A Fast Multipole Method (FMM) tree that organises source points into a hierarchical spatial
/// structure to accelerate kernel summation tasks.
///
/// The tree is adaptively refined, with optional sparse leaf pruning.
/// It efficiently precomputes all operators (M2M and M2L) required for far-field approximation.
///
/// The generic parameter `K` must implement [`KernelFunction`]
#[derive(Debug)]
pub struct FmmTree<K: KernelFunction> {
    /// Source point locations used to build the tree.
    ///
    /// Expected to be an Arc wrapped [`faer::Mat<f64>`](https://docs.rs/faer/latest/faer/mat/type.Mat.html)
    /// with shape (N, D), where N is the number of points and D is the dimensionality.
    pub source_points: Arc<Mat<f64>>,

    /// Number of Chebyshev interpolation nodes per dimension, chosen from the accuracy.
    interpolation_order: usize,

    /// The kernel function used for interaction computations.
    kernel: K,

    /// Center of the root cell’s bounding box.
    center: Vec<f64>,

    /// Half the length of the root cell’s bounding box.
    radius: f64,

    /// Number of right-hand sides to evaluate.
    nrhs: usize,

    /// Spatial dimensionality of the tree (1D, 2D, or 3D).
    dimensions: Dimensions,

    /// Maximum number of points allowed in a leaf cell before subdivision.
    max_points_per_cell: usize,

    /// Maximum tree depth (i.e., number of refinement levels).
    depth: u64,

    /// Tree structure and interaction lists (u, v) built during setup
    tree_lists: TreeLists,

    /// Precomputed interpolation and low-rank approximation operators for fast evaluation.
    precompute_operators: PrecomputeOperators,

    /// Multipole coefficients for each cell in the tree of shape (N, S x K), where N is the
    /// number of Chebyshev nodes in all dimensions, S is the number of source-containing cells in
    /// the tree and K is the number of right-hand sides of source/target values.
    multipole_coefficients: Mat<f64>,

    /// Local coefficients for each cell in the tree of shape (N, M x K), where N is the
    /// number of Chebyshev nodes in all dimensions, M is the number of cells in the tree and
    /// K is the number of right-hand sides of source/target values.
    local_coefficients: Mat<f64>,

    /// Whether to store empty leaf nodes or not.
    sparse_tree: bool,

    /// Low-rank compression type for M2L interactions.
    compression_type: M2LCompressionType,

    /// Chunk size for evaluating batches of target points during leaf pass.
    eval_chunk_size: usize,
}

impl<K: KernelFunction + Send + Sync> FmmTree<K> {
    /// Constructs a new [`FmmTree`] from the given source points and parameters.
    ///
    /// # Arguments
    /// * `source_points`: Arc wrapped input matrix of shape (N, D), where N is the number of points, D is the dimensionality.
    /// * `accuracy`: Accuracy of the far-field approximation.
    /// * `kernel_function`: Kernel function used for evaluating interactions.
    ///    Must implement [`KernelFunction`]
    /// * `sparse`: If `true`, constructs a sparse tree that omits empty leaves.
    /// * `extents`: Optional bounding box `[mins..., maxs...]`; if `None`, computed from data.
    /// * `params`: Optional parameters for tuning the FMM performance.
    ///
    /// # Returns
    /// * A fully initialised [`FmmTree`] with all data structures allocated and tree built.    
    pub fn new(
        source_points: Arc<Mat<f64>>,
        accuracy: f64,
        kernel: K,
        sparse: bool,
        extents: Option<Vec<f64>>,
        params: Option<FmmParams>,
    ) -> Self {
        Self::new_with_targets(
            source_points,
            accuracy,
            kernel,
            sparse,
            extents,
            params,
            None,
        )
    }
    /// Constructs a new [`FmmTree`] from the given source points and parameters.
    ///
    /// # Arguments
    /// * `source_points`: Arc wrapped input matrix of shape (N, D), where N is the number of points, D is the dimensionality.
    /// * `accuracy`: Accuracy of the far-field approximation.
    /// * `kernel_function`: Kernel function used for evaluating interactions.
    ///    Must implement [`KernelFunction`]
    /// * `sparse`: If `true`, constructs a sparse tree that omits empty leaves.
    /// * `extents`: Optional bounding box `[mins..., maxs...]`; if `None`, computed from data.
    /// * `params`: Optional parameters for tuning the FMM performance.
    /// * `targets`: Optional targets used in refinment when building the tree when `sparse`=false.
    ///
    /// # Returns
    /// * A fully initialised [`FmmTree`] with all data structures allocated and tree built.
    pub fn new_with_targets(
        source_points: Arc<Mat<f64>>,
        accuracy: f64,
        kernel: K,
        sparse: bool,
        extents: Option<Vec<f64>>,
        params: Option<FmmParams>,
        targets: Option<EvaluationTargets<'_>>,
    ) -> Self {
        let tree_extents = match extents.is_some() {
            true => extents.unwrap().clone(),
            false => utils::get_pointarray_extents(&source_points),
        };

        let fmm_params = match params.is_some() {
            true => params.unwrap(),
            false => FmmParams::new_defaults(),
        };

        let dim = tree_extents.len() / 2;

        let dimensions = match dim {
            1 => Dimensions::One,
            2 => Dimensions::Two,
            3 => Dimensions::Three,
            _ => panic!("Unsupported number of dimensions: {}", dim),
        };

        let (center, radius) = morton::calculate_tree_center_and_radius(&tree_extents);

        // Choose the interpolation order from the requested accuracy (unless it is given)
        // before building the tree, so that it can be used to refine the tree.
        let interpolation_order = match fmm_params.interpolation_order {
            Some(order) => {
                assert!(order >= 1, "interpolation order must be positive");
                order
            }
            None => chebyshev::interpolation_order_for_accuracy(&kernel, accuracy, dim, radius),
        };

        let tree_lists = TreeLists {
            tree: HashSet::default(),
            leaves: HashSet::default(),
            children: HashMap::default(),
            u_lists: HashMap::default(),
            v_lists: HashMap::default(),
            s_lists: HashMap::default(),
            c_lists: HashMap::default(),
            level_cells_map: HashMap::default(),
            key_to_index_map: HashMap::default(),
            source_key_to_index_map: HashMap::default(),
            leaf_source_indices: HashMap::default(),
            leaf_target_indices: HashMap::default(),
        };

        let precompute_operators = PrecomputeOperators {
            num_nodes_nd: usize::default(),
            polynomial_nodes: Mat::new(),
            m2m_transfer_operators: Mat::new(),
            u: HashMap::default(),
            vt: HashMap::default(),
            correction_operators: HashMap::default(),
            permutation_indices: Vec::default(),
            inverse_permutations: Vec::default(),
            permutation_lookups: Vec::default(),
            reference_vector_lookups: Vec::default(),
            m2l_scaling: None,
        };

        let mut tree = Self {
            source_points,
            interpolation_order,
            kernel,
            center,
            radius,
            nrhs: 1usize,
            dimensions,
            max_points_per_cell: fmm_params.max_points_per_cell,
            depth: 0,
            tree_lists,
            precompute_operators,
            multipole_coefficients: Mat::<f64>::new(),
            local_coefficients: Mat::<f64>::new(),
            sparse_tree: sparse,
            compression_type: fmm_params.compression_type,
            eval_chunk_size: fmm_params.eval_chunk_size,
        };

        tree.build_tree(targets);

        tree
    }

    fn build_tree(&mut self, targets: Option<EvaluationTargets<'_>>) {
        let breakpoint = K::PIECEWISE.then(|| self.kernel.breakpoint());

        self.tree_lists = linear_tree::build_tree(
            self.source_points.as_mat_ref(),
            &self.center,
            self.radius,
            self.max_points_per_cell,
            !self.sparse_tree,
            &mut self.depth,
            self.dimensions,
            self.interpolation_order,
            targets,
            breakpoint,
        );

        // The distinct operators that the c_lists of a piecewise kernel use.
        let mut correction_keys = BTreeSet::new();
        for (&key, c_list) in &self.tree_lists.c_lists {
            for &source in c_list {
                correction_keys.insert(self.correction_key(key, source).0);
            }
        }
        let correction_keys: Vec<chebyshev::CorrectionKey> = correction_keys.into_iter().collect();

        self.precompute_operators = chebyshev::precompute_approximation_operators(
            self.interpolation_order,
            self.dimensions as usize,
            self.radius,
            self.depth,
            &self.kernel,
            &self.compression_type,
            breakpoint,
            &correction_keys,
        );
    }

    /// The key of the correction operator from a source cell to a target cell, and the
    /// index of the permutation that maps the pair onto the operator's reference vector.
    fn correction_key(&self, key: u64, source: u64) -> (chebyshev::CorrectionKey, usize) {
        let (center, length) =
            morton::get_center_length(key, &self.center, self.radius, &self.dimensions);
        let (source_center, source_length) =
            morton::get_center_length(source, &self.center, self.radius, &self.dimensions);

        chebyshev::correction_key(
            (&center, length, morton::get_level(key)),
            (&source_center, source_length, morton::get_level(source)),
        )
    }

    /// The interpolation order chosen from the requested accuracy.
    pub fn interpolation_order(&self) -> usize {
        self.interpolation_order
    }

    /// Leaf membership of the source points: entry `i` labels the leaf containing source
    /// point `i`, with leaves numbered in increasing Morton order.
    pub fn source_leaf_labels(&self) -> Vec<usize> {
        let mut leaves: Vec<&u64> = self.tree_lists.leaf_source_indices.keys().collect();
        leaves.sort_unstable();
        let mut labels = vec![usize::MAX; self.source_points.nrows()];
        for (label, leaf) in leaves.into_iter().enumerate() {
            for &index in &self.tree_lists.leaf_source_indices[leaf] {
                labels[index] = label;
            }
        }
        labels
    }

    /// Performs an upward pass of the tree to set the multipole coefficients.
    ///
    /// Sources may carry a gradient weight as well as a weight. A source `y` with weight
    /// `w` and gradient weight `b` contributes `w K(x - y) - b . grad K(x - y)` at a target
    /// `x`, where the gradient is with respect to the target. Its gradient at the target is
    /// therefore `w grad K(x - y) - hess K(x - y) b`. Together with evaluating values,
    /// gradients, or both at the targets, this gives sums of the kernel, of its gradient
    /// and of its Hessian.
    ///
    /// Pass the same `weights` and `gradient_weights` to the evaluations that follow.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values)
    /// * `gradient_weights`: Optional matrix of shape (N, K x D), where D is the dimensionality, laid out as
    ///              `[rhs0_dx, rhs0_dy, rhs0_dz, rhs1_dx, ...]`, truncated to the tree dimensionality.
    ///
    /// # Errors
    /// * [`FmmError::KernelDoesNotSupportHessians`]: If gradient weights are given and the kernel
    ///   does not support Hessian evaluation.
    pub fn set_weights(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
    ) -> Result<(), FmmError> {
        self.check_gradient_weights(weights, gradient_weights)?;

        self.nrhs = weights.ncols();
        self.reset_multipole_coefficients();

        self.upward_pass(&weights, gradient_weights);

        Ok(())
    }

    /// Checks the shape of gradient weights and that the kernel supports them.
    fn check_gradient_weights(
        &self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
    ) -> Result<(), FmmError> {
        let Some(gradient_weights) = gradient_weights else {
            return Ok(());
        };

        let dims = self.dimensions as usize;
        assert_eq!(
            gradient_weights.shape(),
            (weights.nrows(), weights.ncols() * dims),
            "gradient weights must have shape (N, K x D)"
        );

        if self.source_points.nrows() > 0 {
            let source = self.source_points.row(0);
            let (mut gradient, mut hessian) = ([0.0; 3], [0.0; 9]);
            let supported = self
                .kernel
                .evaluate_value_gradient_hessian(
                    source,
                    source,
                    &mut gradient[..dims],
                    &mut hessian[..dims * dims],
                )
                .is_some();
            // The correction of a piecewise kernel has no Hessian.
            if !supported || K::PIECEWISE {
                return Err(FmmError::KernelDoesNotSupportHessians);
            }
        }

        Ok(())
    }

    /// Performs a single downward pass of the tree and evaluates the values at
    /// `value_targets` and the gradients at `gradient_targets`.
    ///
    /// Either set of targets may be empty, to evaluate just values or just gradients.
    /// With gradient weights (see [`FmmTree::set_weights`]), this evaluates each block of a Hermite interpolation matrix-vector product in one call.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K) of the source point weights last set on the tree.
    /// * `gradient_weights`: Matrix of shape (N, K x D) of the source point gradient weights
    ///              last set on the tree, if any.
    /// * `value_targets`: Matrix of shape (M, D) of the points to evaluate values at.
    /// * `gradient_targets`: Matrix of shape (G, D) of the points to evaluate gradients at.
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K).
    /// * `gradients` : Matrix of shape `(G, K * D)`, laid out as
    ///     `[rhs0_dx, rhs0_dy, rhs0_dz, rhs1_dx, ...]`, truncated to the tree dimensionality.
    pub fn evaluate_values_and_gradients(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        value_targets: MatRef<f64>,
        gradient_targets: MatRef<f64>,
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        self.check_gradient_weights(weights, gradient_weights)?;

        let dimensions = self.dimensions as usize;
        let value_targets = EvaluationTargets::Points(value_targets);
        let gradient_targets = EvaluationTargets::Points(gradient_targets);

        self._set_leaf_target_indices(gradient_targets)?;
        self.check_kernel_supports_gradients(gradient_targets, true)?;
        let gradient_leaves = std::mem::take(&mut self.tree_lists.leaf_target_indices);
        self._set_leaf_target_indices(value_targets)?;

        let cells_with_targets: HashSet<u64> = gradient_leaves
            .par_iter()
            .chain(self.tree_lists.leaf_target_indices.par_iter())
            .flat_map(|(&leaf, _)| morton::get_ancestors(leaf, &self.dimensions))
            .collect();

        self.reset_local_coefficients();
        self.downward_pass(&cells_with_targets);

        let target_values = Mat::<f64>::zeros(value_targets.point_count(), self.nrhs);
        let gradients = Mat::<f64>::zeros(gradient_targets.point_count(), self.nrhs * dimensions);

        self.leaf_pass(
            weights,
            gradient_weights,
            value_targets,
            false,
            Some(target_values.as_ref()),
            None,
        );

        self.tree_lists.leaf_target_indices = gradient_leaves;
        self.leaf_pass(
            weights,
            gradient_weights,
            gradient_targets,
            true,
            None,
            Some(gradients.as_ref()),
        );

        Ok((target_values, gradients))
    }

    /// Performs a downward pass of the tree to set the local coefficients and
    /// then performs a leaf evaluation pass to evaluate the values at the
    /// target locations.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values)
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    /// * `target points`: Matrix of shape (N, D), where N is the number of target points and D is the dimensionality.
    pub fn evaluate(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: MatRef<f64>,
    ) -> Result<Mat<f64>, FmmError> {
        let (target_values, _) = self._eval::<false>(
            weights,
            gradient_weights,
            EvaluationTargets::Points(target_points),
        )?;
        Ok(target_values)
    }

    /// Performs a downward pass of the tree to set the local coefficients and
    /// then performs a leaf evaluation pass to evaluate the values and gradients at the
    /// target locations.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values)
    /// * `target points`: Matrix of shape (N, D), where N is the number of target points and D is the dimensionality.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of target points and K is the number of right-hand sides evaluated.
    /// * `gradients` : Matrix of shape `(M, K * D)` where M is the number of target points, K is the number of right-hand-sides evaluated
    ///     and D is the dimensionality.
    ///     Gradient columns are laid out as `[rhs0_dx, rhs0_dy, rhs0_dz, rhs1_dx, ...]`, truncated to the tree dimensionality.    
    pub fn evaluate_with_gradients(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: MatRef<f64>,
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        let (target_values, gradients) = self._eval::<true>(
            weights,
            gradient_weights,
            EvaluationTargets::Points(target_points),
        )?;
        Ok((target_values, gradients.unwrap()))
    }

    /// Number of targets in each bounded evaluation chunk.
    pub fn target_chunk_size(&self) -> usize {
        self.eval_chunk_size
    }

    /// Performs a downward pass of the tree to set the local coefficients and
    /// then performs a leaf evaluation pass to evaluate the values at the
    /// grid target locations.
    ///
    /// Call [`FmmTree::set_weights`] before evaluating, and repeat that step whenever the weights change.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values). Must match the weights used to set the multipole coefficients.
    /// * `grid`: Regular target grid with the same dimensionality as the tree.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of grid targets and K is the number of right-hand sides evaluated.
    ///   Rows follow C order, with the last grid axis varying fastest.
    ///
    /// # Errors
    /// * [`FmmError::InvalidTargets`]: If the grid dimensionality differs from the tree or the grid is not completely covered by its leaf cells.
    ///   Sparse trees may omit cells containing grid targets.
    ///
    /// # Notes
    /// Target coordinates are generated as needed, without storing the complete coordinate matrix.
    pub fn evaluate_grid(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        grid: &TargetGrid,
    ) -> Result<Mat<f64>, FmmError> {
        let (values, gradients) =
            self._eval::<false>(weights, gradient_weights, EvaluationTargets::Grid(grid))?;
        let _ = gradients;
        Ok(values)
    }

    /// Performs a downward pass of the tree to set the local coefficients and
    /// then performs a leaf evaluation pass to evaluate the values and gradients at the
    /// grid target locations.
    ///
    /// Call [`FmmTree::set_weights`] before evaluating, and repeat that step whenever the weights change.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values). Must match the weights used to set the multipole coefficients.
    /// * `grid`: Regular target grid with the same dimensionality as the tree.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of grid targets and K is the number of right-hand sides evaluated.
    ///   Rows follow C order, with the last grid axis varying fastest.
    /// * `gradients` : Matrix of shape `(M, K * D)` where M is the number of grid targets, K is the number of right-hand-sides evaluated
    ///     and D is the dimensionality.
    ///     Gradient columns are laid out as `[rhs0_dx, rhs0_dy, rhs0_dz, rhs1_dx, ...]`, truncated to the tree dimensionality.
    ///
    /// # Errors
    /// * [`FmmError::InvalidTargets`]: If the grid dimensionality differs from the tree or the grid is not completely covered by its leaf cells.
    ///   Sparse trees may omit cells containing grid targets.
    /// * [`FmmError::KernelDoesNotSupportGradients`]: If the kernel does not support gradient evaluation.
    ///
    /// # Notes
    /// Target coordinates are generated as needed, without storing the complete coordinate matrix.
    pub fn evaluate_grid_with_gradients(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        grid: &TargetGrid,
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        let (values, gradients) =
            self._eval::<true>(weights, gradient_weights, EvaluationTargets::Grid(grid))?;
        Ok((values, gradients.unwrap()))
    }

    /// Performs a leaf evaluation pass to calculate the values at the grid target locations. Intended to be
    /// used after [`FmmTree::set_local_coefficients`], for when repeated calls to this function are desired,
    /// such as when using 'surface following' isosurface generation algorithms.
    ///
    /// Call [`FmmTree::set_weights`] followed by [`FmmTree::set_local_coefficients`] before evaluating.
    /// If the weights change, repeat both steps before calling this method again.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values). Must match the weights used to set the multipole coefficients.
    /// * `grid`: Regular target grid with the same dimensionality as the tree.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of grid targets and K is the number of right-hand sides evaluated.
    ///   Rows follow C order, with the last grid axis varying fastest.
    ///
    /// # Errors
    /// * [`FmmError::InvalidTargets`]: If the grid dimensionality differs from the tree or the grid is not completely covered by its leaf cells.
    ///   Sparse trees may omit cells containing grid targets.
    ///
    /// # Notes
    /// Target coordinates are generated as needed, without storing the complete coordinate matrix.
    pub fn evaluate_grid_leaves(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        grid: &TargetGrid,
    ) -> Result<Mat<f64>, FmmError> {
        let (values, gradients) =
            self._eval_leaves::<false>(weights, gradient_weights, EvaluationTargets::Grid(grid))?;
        let _ = gradients;
        Ok(values)
    }

    /// Performs a leaf evaluation pass to calculate the values and gradients at the grid target locations. Intended to be
    /// used after [`FmmTree::set_local_coefficients`], for when repeated calls to this function are desired,
    /// such as when using 'surface following' isosurface generation algorithms.
    ///
    /// Call [`FmmTree::set_weights`] followed by [`FmmTree::set_local_coefficients`] before evaluating.
    /// If the weights change, repeat both steps before calling this method again.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values). Must match the weights used to set the multipole coefficients.
    /// * `grid`: Regular target grid with the same dimensionality as the tree.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of grid targets and K is the number of right-hand sides evaluated.
    ///   Rows follow C order, with the last grid axis varying fastest.
    /// * `gradients` : Matrix of shape `(M, K * D)` where M is the number of grid targets, K is the number of right-hand-sides evaluated
    ///     and D is the dimensionality.
    ///     Gradient columns are laid out as `[rhs0_dx, rhs0_dy, rhs0_dz, rhs1_dx, ...]`, truncated to the tree dimensionality.
    ///
    /// # Errors
    /// * [`FmmError::InvalidTargets`]: If the grid dimensionality differs from the tree or the grid is not completely covered by its leaf cells.
    ///   Sparse trees may omit cells containing grid targets.
    /// * [`FmmError::KernelDoesNotSupportGradients`]: If the kernel does not support gradient evaluation.
    ///
    /// # Notes
    /// Target coordinates are generated as needed, without storing the complete coordinate matrix.
    pub fn evaluate_grid_leaves_with_gradients(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        grid: &TargetGrid,
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        let (values, gradients) =
            self._eval_leaves::<true>(weights, gradient_weights, EvaluationTargets::Grid(grid))?;
        Ok((values, gradients.unwrap()))
    }

    /// Assign targets to leaves and check grid coverage before allocating output.
    /// Shared by the full evaluator and the evaluator that reuses local coefficients.
    fn _set_leaf_target_indices(
        &mut self,
        target_points: EvaluationTargets<'_>,
    ) -> Result<(), FmmError> {
        let ntarget_points = target_points.point_count();
        let dimensions = self.dimensions as usize;

        if target_points.dimensions() != dimensions {
            return Err(FmmError::InvalidTargets(
                "target and tree dimensions differ",
            ));
        }

        self.tree_lists.leaf_target_indices = match target_points {
            EvaluationTargets::Points(points) => {
                let targets_to_keys = linear_tree::points_to_keys(
                    points,
                    &self.tree_lists.leaves,
                    self.depth,
                    &self.center,
                    self.radius,
                    &self.dimensions,
                )?;

                linear_tree::get_points_to_leaves_map(&targets_to_keys)
                    .into_iter()
                    .map(|(leaf, indices)| (leaf, LeafTargetIndices::Points(indices)))
                    .collect()
            }

            EvaluationTargets::Grid(grid) => self
                .tree_lists
                .leaves
                .par_iter()
                .filter_map(|&leaf| {
                    let ranges =
                        grid.cell_ranges(leaf, &self.center, self.radius, &self.dimensions);

                    let count: usize = ranges.iter().map(|range| range.len()).product();

                    if count == 0 {
                        None
                    } else {
                        Some((leaf, LeafTargetIndices::Grid { ranges, count }))
                    }
                })
                .collect(),
        };

        // Sparse trees or grids outside the root can leave samples uncovered.
        // Detect this before allocating or evaluating the output.
        if matches!(target_points, EvaluationTargets::Grid(_)) {
            let covered: usize = self
                .tree_lists
                .leaf_target_indices
                .values()
                .map(LeafTargetIndices::len)
                .sum();

            if covered != ntarget_points {
                return Err(FmmError::InvalidTargets(
                    "grid is not completely covered by the tree",
                ));
            }
        }

        Ok(())
    }

    /// Internal helper function for evaluating with or without gradients.
    fn _eval<const WITH_GRADS: bool>(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: EvaluationTargets<'_>,
    ) -> Result<(Mat<f64>, Option<Mat<f64>>), FmmError> {
        self.check_gradient_weights(weights, gradient_weights)?;

        let ntarget_points = target_points.point_count();
        let dimensions = self.dimensions as usize;

        self._set_leaf_target_indices(target_points)?;

        if WITH_GRADS {
            self.check_kernel_supports_gradients(target_points, true)?;
        }

        let cells_with_targets: HashSet<u64> = self
            .tree_lists
            .leaf_target_indices
            .par_iter()
            .flat_map(|(&leaf, _)| morton::get_ancestors(leaf, &self.dimensions))
            .collect();

        self.reset_local_coefficients();
        self.downward_pass(&cells_with_targets);

        let target_values = Mat::<f64>::zeros(ntarget_points, self.nrhs);

        let gradients =
            WITH_GRADS.then(|| Mat::<f64>::zeros(ntarget_points, self.nrhs * dimensions));

        self.leaf_pass(
            weights,
            gradient_weights,
            target_points,
            WITH_GRADS,
            Some(target_values.as_ref()),
            gradients.as_ref().map(|matrix| matrix.as_ref()),
        );

        Ok((target_values, gradients))
    }

    /// Performs a downward pass of the tree to set the local coefficients. Intended to be used
    /// after calling [`FmmTree::set_weights`] and before calling [`FmmTree::evaluate_leaves`].
    pub fn set_local_coefficients(&mut self) {
        self.reset_local_coefficients();

        let full_tree_set: HashSet<u64> = self.tree_lists.tree.iter().cloned().collect();

        self.downward_pass(&full_tree_set);
    }

    /// Performs a leaf evaluation pass to calculate the values at the target locations. Intended to be
    /// used after [`FmmTree::set_local_coefficients`], for when repeated calls to this function are desired,
    /// such as when using 'surface following' isosurface generation algorithms.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values)
    /// * `target_points`: Matrix of shape (N, D), where N is the number of target points and D is the dimensionality.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of target points and K is the number of right-hand sides evaluated.
    pub fn evaluate_leaves(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: MatRef<f64>,
    ) -> Result<Mat<f64>, FmmError> {
        let (target_values, _) = self._eval_leaves::<false>(
            weights,
            gradient_weights,
            EvaluationTargets::Points(target_points),
        )?;
        Ok(target_values)
    }

    /// Performs a leaf evaluation pass to calculate the values and gradients at the target locations. Intended to be
    /// used after [`FmmTree::set_local_coefficients`], for when repeated calls to this function are desired,
    /// such as when using 'surface following' isosurface generation algorithms.
    ///
    /// # Arguments
    /// * `weights`: Matrix of shape (N, K), where N is the number of source points and K is the number of right-hand sides
    ///              to evaluate, containing source point weights (values)
    /// * `target_points`: Matrix of shape (N, D), where N is the number of target points and D is the dimensionality.
    /// * `gradient_weights`: Optional matrix of shape (N, K x D) of the source point gradient weights.
    ///              Must match the gradient weights passed to [`FmmTree::set_weights`].
    ///
    /// # Returns
    /// * `target_values` : Matrix of shape (M, K), where M is the number of target points and K is the number of right-hand sides evaluated.
    /// * `gradients` : Matrix of shape `(M, K * D)` where M is the number of target points, K is the number of right-hand-sides evaluated
    ///     and D is the dimensionality.
    ///     Gradient columns are laid out as `[rhs0_dx, rhs0_dy, rhs0_dz, rhs1_dx, ...]`, truncated to the tree dimensionality.   
    pub fn evaluate_leaves_with_gradients(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: MatRef<f64>,
    ) -> Result<(Mat<f64>, Mat<f64>), FmmError> {
        let (target_values, gradients) = self._eval_leaves::<true>(
            weights,
            gradient_weights,
            EvaluationTargets::Points(target_points),
        )?;
        Ok((target_values, gradients.unwrap()))
    }

    /// Internal helper function for evaluating leaf cells with or without gradients.
    fn _eval_leaves<const WITH_GRADS: bool>(
        &mut self,
        weights: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: EvaluationTargets<'_>,
    ) -> Result<(Mat<f64>, Option<Mat<f64>>), FmmError> {
        self.check_gradient_weights(weights, gradient_weights)?;

        let ntarget_points = target_points.point_count();
        let dimensions = self.dimensions as usize;

        self._set_leaf_target_indices(target_points)?;

        if WITH_GRADS {
            self.check_kernel_supports_gradients(target_points, true)?;
        }

        let target_values = Mat::<f64>::zeros(ntarget_points, self.nrhs);

        let gradients =
            WITH_GRADS.then(|| Mat::<f64>::zeros(ntarget_points, self.nrhs * dimensions));

        self.leaf_pass(
            weights,
            gradient_weights,
            target_points,
            WITH_GRADS,
            Some(target_values.as_ref()),
            gradients.as_ref().map(|matrix| matrix.as_ref()),
        );

        Ok((target_values, gradients))
    }

    /// Resets the multipole coefficients to zeros.
    fn reset_multipole_coefficients(&mut self) {
        let rows = self.precompute_operators.num_nodes_nd;
        let cols = self.tree_lists.source_key_to_index_map.len() * self.nrhs;
        if self.multipole_coefficients.nrows() != rows
            || self.multipole_coefficients.ncols() != cols
        {
            self.multipole_coefficients = Mat::<f64>::zeros(rows, cols);
        } else {
            // Matvecs commonly replace weights without changing the RHS count.
            self.multipole_coefficients.fill(0.0);
        }
    }

    /// Resets the local coefficients to zeros.
    fn reset_local_coefficients(&mut self) {
        self.local_coefficients = Mat::<f64>::zeros(
            self.precompute_operators.num_nodes_nd,
            self.tree_lists.tree.len() * self.nrhs,
        );
    }

    fn check_kernel_supports_gradients(
        &self,
        target_points: EvaluationTargets<'_>,
        evaluate_gradients: bool,
    ) -> Result<(), FmmError> {
        if !evaluate_gradients
            || target_points.point_count() == 0
            || self.source_points.nrows() == 0
        {
            return Ok(());
        }

        let dims = self.dimensions as usize;
        let mut target_buffer = [0.0; 3];
        let mut gradient_buffer = [0.0; 3];

        let target = target_points.target(0, &mut target_buffer);

        if self
            .kernel
            .evaluate_value_gradient(
                target,
                self.source_points.row(0),
                &mut gradient_buffer[..dims],
            )
            .is_none()
        {
            return Err(FmmError::KernelDoesNotSupportGradients);
        }

        if K::PIECEWISE
            && self
                .kernel
                .evaluate_correction_value_gradient(
                    target,
                    self.source_points.row(0),
                    &mut gradient_buffer[..dims],
                )
                .is_none()
        {
            return Err(FmmError::KernelDoesNotSupportGradients);
        }

        Ok(())
    }

    /// Performs the upward pass of the tree:
    /// * `P2M`: Maps source point values to multipole expansions at the
    ///   Chebyshev nodes of each leaf cell.
    /// * `M2M`: Recursively translates and aggregates child multipole
    ///   expansions to their parent cells, level by level, moving up the tree.
    ///
    fn upward_pass(&mut self, source_values: &MatRef<f64>, gradient_weights: Option<MatRef<f64>>) {
        let multipole_coefficients_ref = &self.multipole_coefficients;

        self.tree_lists
            .leaf_source_indices
            .par_iter()
            .for_each(|(key, _)| {
                self.particle_to_multipole(
                    *key,
                    &multipole_coefficients_ref,
                    &source_values,
                    gradient_weights,
                );
            });

        for level in (1..self.depth).into_iter().rev() {
            let level_keys = self
                .tree_lists
                .level_cells_map
                .get(&(level as u64))
                .unwrap();

            level_keys.par_iter().for_each(|parent| {
                if self
                    .tree_lists
                    .source_key_to_index_map
                    .contains_key(&parent)
                {
                    self.multipole_to_multipole(&parent, &multipole_coefficients_ref);
                }
            });
        }
    }

    /// Maps source points to Chebyshev nodes in the cell.
    fn particle_to_multipole(
        &self,
        key: u64,
        multipole_coefficients_ref: &Mat<f64>,
        source_values: &MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
    ) {
        let (center, length) =
            morton::get_center_length(key, &self.center, self.radius, &self.dimensions);

        if let Some(cell_source_indices) = self.tree_lists.leaf_source_indices.get(&key) {
            let dims = self.dimensions as usize;
            let num_nodes = self.precompute_operators.num_nodes_nd;

            // The transfer matrices have a row for each point, so the points of the leaf
            // are taken in chunks that bound their size.
            let channels = if gradient_weights.is_some() {
                1 + dims
            } else {
                1
            };
            let chunk_size = (P2M_TRANSFER_ELEMENTS / (num_nodes * channels)).max(1);

            let mut coefficients = Mat::<f64>::zeros(num_nodes, self.nrhs);

            for chunk_source_indices in cell_source_indices.chunks(chunk_size) {
                let chunk_source_indices = chunk_source_indices.to_vec();

                let mut chunk_point_locations =
                    utils::select_mat_rows(self.source_points.as_mat_ref(), &chunk_source_indices);

                let chunk_source_values = Mat::<f64>::from_fn(
                    chunk_source_indices.len(),
                    source_values.shape().1,
                    |i, j| *source_values.get(chunk_source_indices[i], j),
                );

                let chunk_multipole_transfer = chebyshev::get_approximation_coefficients(
                    self.interpolation_order,
                    &mut chunk_point_locations,
                    &center,
                    &length,
                    &self.precompute_operators.polynomial_nodes,
                    &dims,
                    gradient_weights.is_some(),
                );

                for j in 0..self.nrhs {
                    let mut chunk_coefficients = (chunk_source_values.col(j).transpose()
                        * &chunk_multipole_transfer.values)
                        .transpose()
                        .to_owned();

                    // A gradient weight multiplies the derivative of the kernel with
                    // respect to the source, which the derivative of the source's
                    // interpolation weights approximates.
                    if let Some(gradient_weights) = gradient_weights {
                        let gradients = chunk_multipole_transfer
                            .gradients
                            .as_ref()
                            .expect("gradient weights require gradient coefficients");
                        for d in 0..dims {
                            let chunk_gradient_weights =
                                Mat::<f64>::from_fn(chunk_source_indices.len(), 1, |i, _| {
                                    gradient_weights[(chunk_source_indices[i], j * dims + d)]
                                });
                            chunk_coefficients +=
                                gradients.subcols(d * num_nodes, num_nodes).transpose()
                                    * chunk_gradient_weights.col(0);
                        }
                    }

                    for idx in 0..num_nodes {
                        coefficients[(idx, j)] += chunk_coefficients[idx];
                    }
                }
            }

            for j in 0..self.nrhs {
                let column_index = self.tree_lists.source_key_to_index_map.get(&key).unwrap()
                    + j * self.tree_lists.source_key_to_index_map.len();

                unsafe {
                    let cell_ptr =
                        multipole_coefficients_ref.col(column_index).as_ptr() as *mut f64;

                    (0..num_nodes).into_iter().for_each(|idx| {
                        *cell_ptr.add(idx) += coefficients[(idx, j)];
                    });
                }
            }
        }
    }

    /// Propogates the multipole expansions from children into their parent
    fn multipole_to_multipole(&self, parent: &u64, multipole_coefficients_ref: &Mat<f64>) {
        let parent_children = self.tree_lists.children.get(&parent).unwrap();
        let num_nodes = self.precompute_operators.num_nodes_nd;
        let dimensions = self.dimensions as usize;

        // Reuse the same tensor-product scratch space for every child and
        // right-hand side handled by this parent.
        let mut scratch = [
            Mat::<f64>::zeros(num_nodes, 1),
            Mat::<f64>::zeros(num_nodes, 1),
        ];

        for j in 0..self.nrhs {
            let parent_column_index = self
                .tree_lists
                .source_key_to_index_map
                .get(&parent)
                .unwrap()
                + j * self.tree_lists.source_key_to_index_map.len();

            unsafe {
                let parent_ptr =
                    multipole_coefficients_ref.col(parent_column_index).as_ptr() as *mut f64;

                parent_children.iter().for_each(|child_key| {
                    let Some(&child_index_in_storage) =
                        self.tree_lists.source_key_to_index_map.get(child_key)
                    else {
                        return; // Empty source children have no multipole storage.
                    };
                    let child_column_index =
                        child_index_in_storage + j * self.tree_lists.source_key_to_index_map.len();

                    let child_index = morton::get_child_index(&child_key, &self.dimensions);

                    chebyshev::apply_cheb_tensor_transfer(
                        multipole_coefficients_ref.col_as_slice(child_column_index),
                        &mut scratch,
                        self.precompute_operators.m2m_transfer_operators.as_ref(),
                        child_index,
                        self.interpolation_order,
                        dimensions,
                        false,
                    );

                    let child_coefficients = scratch[0].col_as_slice(0);

                    (0..self.precompute_operators.num_nodes_nd)
                        .into_iter()
                        .for_each(|idx| {
                            *parent_ptr.add(idx) += child_coefficients[idx];
                        });
                });
            }
        }
    }

    /// Performs a downward pass down the tree to populate local coefficients:
    /// * `M2L`: Low-rank interactions between non-adjacent same level cells, and for a
    ///   piecewise kernel the corrections of the c_lists.
    /// * `L2L`: Propogate local coefficients from parent to children.
    fn downward_pass(&mut self, cells_with_targets: &HashSet<u64>) {
        let local_coefficients_ref = &self.local_coefficients;

        for level in (1..self.depth + 1).into_iter() {
            let level_keys = self
                .tree_lists
                .level_cells_map
                .get(&(level as u64))
                .unwrap();

            level_keys.par_iter().for_each(|key| {
                if cells_with_targets.contains(&key) {
                    let cell_column_index = self.tree_lists.key_to_index_map.get(&key).unwrap();

                    if let Some(v_list) = self.tree_lists.v_lists.get(&key) {
                        if v_list.len() > 0 {
                            self.multipole_to_local(
                                *key,
                                level,
                                &v_list,
                                &local_coefficients_ref,
                                &cell_column_index,
                            );
                        }
                    }

                    if K::PIECEWISE {
                        if let Some(c_list) = self.tree_lists.c_lists.get(&key) {
                            self.correction_multipole_to_local(
                                *key,
                                &c_list,
                                &local_coefficients_ref,
                                &cell_column_index,
                            );
                        }
                    }
                }
            });
        }

        for level in (1..self.depth + 1).into_iter() {
            let level_keys = self
                .tree_lists
                .level_cells_map
                .get(&(level as u64))
                .unwrap();

            level_keys.par_iter().for_each(|key| {
                if cells_with_targets.contains(&key) {
                    let cell_column_index = self.tree_lists.key_to_index_map.get(&key).unwrap();
                    if let Some(children) = self.tree_lists.children.get(&key) {
                        if children.len() > 0 {
                            self.local_to_local(
                                &children,
                                &local_coefficients_ref,
                                &cell_column_index,
                                &cells_with_targets,
                            );
                        }
                    }
                }
            });
        }
    }

    /// Low-rank interaction between multipoles and locals of two separated cells, using the
    /// v_list for each cell.
    ///
    /// Optimised to leverage symmetries and a blocking scheme to replace many matrix-vector
    /// operations with a few matrix-matrix operations.
    fn multipole_to_local(
        &self,
        key: u64,
        level: u64,
        v_list: &[u64],
        local_coefficients_ref: &Mat<f64>,
        cell_column_index: &usize,
    ) {
        let (cell_center, cell_length) =
            morton::get_center_length(key, &self.center, self.radius, &self.dimensions);

        // Map the v-cells to the unique reference vectors required.
        let mut unique_reference_vectors: BTreeMap<usize, Vec<(u64, usize)>> = BTreeMap::new();

        v_list.iter().for_each(|v_cell| {
            let (v_center, _v_length) =
                morton::get_center_length(*v_cell, &self.center, self.radius, &self.dimensions);

            let vector_between_cells: Vec<i32> = cell_center
                .iter()
                .zip(v_center.iter())
                .map(|(c, v)| ((c - v) / cell_length).round() as i32)
                .collect();

            let wanted_m2l_vector = self.calculate_m2l_transfer_index(&vector_between_cells);

            let wanted_reference_vector =
                self.precompute_operators.reference_vector_lookups[wanted_m2l_vector];

            unique_reference_vectors
                .entry(wanted_reference_vector)
                .or_insert(Vec::new())
                .push((
                    v_cell.clone(),
                    self.precompute_operators.permutation_lookups[wanted_m2l_vector],
                ));
        });

        // Homogeneous kernels store the operators of one level only.
        let scaling = self.precompute_operators.m2l_scaling.as_ref();
        let operator_level = scaling.map_or(level as usize, |scaling| scaling.reference_level);

        unique_reference_vectors
            .iter()
            .for_each(|(reference_cell, v)| {
                let u_lookup_values = self
                    .precompute_operators
                    .u
                    .get(&operator_level)
                    .unwrap()
                    .get(&reference_cell)
                    .unwrap();

                let vt_lookup_values = match self.compression_type {
                    M2LCompressionType::ACA | M2LCompressionType::SVD => Some(
                        self.precompute_operators
                            .vt
                            .get(&operator_level)
                            .unwrap()
                            .get(&reference_cell)
                            .unwrap(),
                    ),
                    M2LCompressionType::None => None,
                };

                let scaling = scaling.map(|scaling| {
                    let (scale, log_scale) = scaling.factors(level as usize);
                    let log_rank = scaling.log_ranks.get(reference_cell).copied().unwrap_or(0);
                    (scale, log_scale, log_rank)
                });

                self.apply_m2l_operator(
                    u_lookup_values,
                    vt_lookup_values,
                    scaling,
                    v,
                    local_coefficients_ref,
                    cell_column_index,
                );
            });
    }

    /// Adds the correction of a piecewise kernel to the locals of a cell from the
    /// multipoles of the cells of its c_list, which lie wholly within the kernel's
    /// breakpoint of it.
    fn correction_multipole_to_local(
        &self,
        key: u64,
        c_list: &[u64],
        local_coefficients_ref: &Mat<f64>,
        cell_column_index: &usize,
    ) {
        // Map the c-cells to the unique operators required.
        let mut unique_operators: BTreeMap<chebyshev::CorrectionKey, Vec<(u64, usize)>> =
            BTreeMap::new();

        c_list.iter().for_each(|c_cell| {
            let (operator, permutation_index) = self.correction_key(key, *c_cell);

            unique_operators
                .entry(operator)
                .or_insert(Vec::new())
                .push((*c_cell, permutation_index));
        });

        unique_operators.iter().for_each(|(operator, c)| {
            // An operator that is negligible is not stored.
            if let Some((u, vt)) = self.precompute_operators.correction_operators.get(operator) {
                self.apply_m2l_operator(
                    u,
                    Some(vt),
                    None,
                    c,
                    local_coefficients_ref,
                    cell_column_index,
                );
            }
        });
    }

    /// Translates the multipoles of source cells that share an operator to the locals of
    /// a cell:
    ///  1) Permute the multipole coefficients for each source cell to align with the
    ///     operator's reference vector
    ///  2) Perform matrix-matrix multiplication
    ///  3) Permute back to the original order
    ///
    /// `sources` holds each source cell and the index of its permutation. `vt` is `None`
    /// for an uncompressed operator. `scaling` holds the factors that scale the operator
    /// of a homogeneous kernel to the cell's level, and the rank of its log term.
    fn apply_m2l_operator(
        &self,
        u: &Mat<f64>,
        vt: Option<&Mat<f64>>,
        scaling: Option<(f64, f64, usize)>,
        sources: &[(u64, usize)],
        local_coefficients_ref: &Mat<f64>,
        cell_column_index: &usize,
    ) {
        for j in 0..self.nrhs {
            let mut permuted_multipole_coefficients =
                Mat::<f64>::zeros(sources.len(), self.precompute_operators.num_nodes_nd);

            sources.iter().enumerate().for_each(|(row_idx, source)| {
                let perm_indices = &self.precompute_operators.permutation_indices[source.1];

                let source_column_index = self
                    .tree_lists
                    .source_key_to_index_map
                    .get(&source.0)
                    .unwrap()
                    + j * self.tree_lists.source_key_to_index_map.len();

                let source_multipole_coefficients =
                    self.multipole_coefficients.col(source_column_index);

                perm_indices
                    .iter()
                    .enumerate()
                    .for_each(|(col_idx, perm_idx)| {
                        permuted_multipole_coefficients[(row_idx, col_idx)] =
                            source_multipole_coefficients[*perm_idx].clone();
                    });
            });

            let mut permuted_local_coefficients: Mat<f64>;

            match vt {
                Some(vt) => {
                    let mut reduced_coefficients = vt * permuted_multipole_coefficients.transpose();

                    // Scale the reduced coefficients, rank × source cells, to this level.
                    if let Some((scale, log_scale, log_rank)) = scaling {
                        let rank = reduced_coefficients.nrows() - log_rank;
                        let mut main = reduced_coefficients.subrows_mut(0, rank);
                        main *= Scale(scale);
                        let mut log = reduced_coefficients.subrows_mut(rank, log_rank);
                        log *= Scale(log_scale);
                    }

                    permuted_local_coefficients = u * reduced_coefficients;
                }
                None => {
                    permuted_local_coefficients = u * permuted_multipole_coefficients.transpose();

                    // Uncompressed operators are only shared between levels for
                    // homogeneous kernels, which scale by a single factor.
                    if let Some((scale, _, _)) = scaling {
                        permuted_local_coefficients *= Scale(scale);
                    }
                }
            }

            unsafe {
                let cell_ptr = local_coefficients_ref
                    .col(*cell_column_index + j * self.tree_lists.tree.len())
                    .as_ptr() as *mut f64;

                sources.iter().enumerate().for_each(|(col_idx, source)| {
                    let inverse_perm = &self.precompute_operators.inverse_permutations[source.1];

                    inverse_perm
                        .iter()
                        .enumerate()
                        .for_each(|(row_idx, perm_idx)| {
                            *cell_ptr.add(row_idx) +=
                                permuted_local_coefficients[(*perm_idx, col_idx)];
                        })
                });
            }
        }
    }

    /// Calculates the index of the M2L vector based on the distance vector between the two cells.
    fn calculate_m2l_transfer_index(&self, vector_between_cell: &Vec<i32>) -> usize {
        let powers = (0..self.dimensions as u32).rev();
        let base: u32 = 7;

        vector_between_cell
            .iter()
            .zip(powers)
            .map(|(v, p)| (base.pow(p) * (*v + 3) as u32) as usize)
            .sum()
    }

    /// Propogates the local coefficients from the parent cell to its children.
    fn local_to_local(
        &self,
        children: &Vec<u64>,
        local_coefficients_ref: &Mat<f64>,
        cell_column_index: &usize,
        cells_with_targets: &HashSet<u64>,
    ) {
        let num_nodes = self.precompute_operators.num_nodes_nd;
        let dimensions = self.dimensions as usize;

        // Reuse the same tensor-product workspace for every relevant child
        // and right-hand side handled by this parent.
        let mut workspace = [
            Mat::<f64>::zeros(num_nodes, 1),
            Mat::<f64>::zeros(num_nodes, 1),
        ];

        for child_key in children {
            if cells_with_targets.contains(child_key) {
                for j in 0..self.nrhs {
                    let parent_column_index = *cell_column_index + j * self.tree_lists.tree.len();

                    let child_column_index =
                        self.tree_lists.key_to_index_map.get(child_key).unwrap()
                            + j * self.tree_lists.tree.len();

                    let child_index = morton::get_child_index(child_key, &self.dimensions);

                    chebyshev::apply_cheb_tensor_transfer(
                        local_coefficients_ref.col_as_slice(parent_column_index),
                        &mut workspace,
                        self.precompute_operators.m2m_transfer_operators.as_ref(),
                        child_index,
                        self.interpolation_order,
                        dimensions,
                        true,
                    );

                    let child_coefficients = workspace[0].col_as_slice(0);

                    unsafe {
                        let child_ptr =
                            local_coefficients_ref.col(child_column_index).as_ptr() as *mut f64;

                        for index in 0..num_nodes {
                            *child_ptr.add(index) += child_coefficients[index];
                        }
                    }
                }
            }
        }
    }

    /// Parallel loop through all leaf cells to evaluate targets. Values and gradients
    /// are each written only where their storage is given.
    fn leaf_pass(
        &self,
        source_values: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: EvaluationTargets,
        evaluate_gradients: bool,
        target_values_ref: Option<MatRef<f64>>,
        target_gradients_ref: Option<MatRef<f64>>,
    ) {
        match (evaluate_gradients, self.dimensions) {
            (false, Dimensions::One) => self.leaf_pass_mode::<false, 1>(
                source_values,
                gradient_weights,
                target_points,
                target_values_ref,
                target_gradients_ref,
            ),
            (false, Dimensions::Two) => self.leaf_pass_mode::<false, 2>(
                source_values,
                gradient_weights,
                target_points,
                target_values_ref,
                target_gradients_ref,
            ),
            (false, Dimensions::Three) => self.leaf_pass_mode::<false, 3>(
                source_values,
                gradient_weights,
                target_points,
                target_values_ref,
                target_gradients_ref,
            ),
            (true, Dimensions::One) => self.leaf_pass_mode::<true, 1>(
                source_values,
                gradient_weights,
                target_points,
                target_values_ref,
                target_gradients_ref,
            ),
            (true, Dimensions::Two) => self.leaf_pass_mode::<true, 2>(
                source_values,
                gradient_weights,
                target_points,
                target_values_ref,
                target_gradients_ref,
            ),
            (true, Dimensions::Three) => self.leaf_pass_mode::<true, 3>(
                source_values,
                gradient_weights,
                target_points,
                target_values_ref,
                target_gradients_ref,
            ),
        }
    }

    fn leaf_pass_mode<const WITH_GRADS: bool, const D: usize>(
        &self,
        source_values: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
        target_points: EvaluationTargets,
        target_values_ref: Option<MatRef<f64>>,
        target_gradients_ref: Option<MatRef<f64>>,
    ) {
        let chunk_size = self.eval_chunk_size.max(1);
        self.tree_lists
            .leaf_target_indices
            .par_iter()
            .flat_map(|(leaf, indices)| {
                let jobs = indices.len().div_ceil(chunk_size);
                (0..jobs)
                    .into_par_iter()
                    .map(move |job| (leaf, indices, job * chunk_size))
            })
            .for_each(|(leaf, indices, start)| {
                let end = (start + chunk_size).min(indices.len());
                // Borrowed for point targets; only grid targets allocate.
                let chunk = indices.chunk(start..end, target_points);

                if let Some(u_list) = self.tree_lists.u_lists.get(leaf) {
                    self.particle_to_particle::<WITH_GRADS, D, false>(
                        u_list,
                        target_points,
                        &chunk,
                        target_values_ref,
                        target_gradients_ref,
                        source_values,
                        gradient_weights,
                    );
                }

                if K::PIECEWISE {
                    if let Some(s_list) = self.tree_lists.s_lists.get(leaf) {
                        self.particle_to_particle::<WITH_GRADS, D, true>(
                            s_list,
                            target_points,
                            &chunk,
                            target_values_ref,
                            target_gradients_ref,
                            source_values,
                            gradient_weights,
                        );
                    }
                }

                self.local_to_particle::<WITH_GRADS>(
                    leaf,
                    &chunk,
                    target_points,
                    target_values_ref,
                    target_gradients_ref,
                );
            });
    }

    /// Direct interaction between the particles of a leaf cell and those of the leaf cells
    /// of a list: the kernel for a u_list, or with `CORRECTION` the correction of a
    /// piecewise kernel for an s_list. With `gradient_weights` the sources also carry
    /// those, see [`FmmTree::set_weights`].
    fn particle_to_particle<const WITH_GRADS: bool, const D: usize, const CORRECTION: bool>(
        &self,
        u_list: &[u64],
        target_points: EvaluationTargets,
        cell_target_indices: &[usize],
        target_values_ref: Option<MatRef<f64>>,
        target_gradients_ref: Option<MatRef<f64>>,
        source_values: MatRef<f64>,
        gradient_weights: Option<MatRef<f64>>,
    ) {
        const B: usize = 4;
        let channels = if WITH_GRADS { D + 1 } else { 1 };
        let nrhs = self.nrhs;
        let stride = nrhs * channels * B;
        // Targets in blocks of `B`, gathered once, and one set of sums per block that is
        // written to the targets after all the source cells.
        let targets: Vec<[[f64; D]; B]> = cell_target_indices
            .chunks(B)
            .map(|indices| {
                std::array::from_fn(|t| {
                    std::array::from_fn(|d| {
                        if t < indices.len() {
                            target_points.coordinate(indices[t], d)
                        } else {
                            0.0
                        }
                    })
                })
            })
            .collect();
        let mut sums = vec![0.0; targets.len() * stride];
        let mut sources: Vec<[f64; D]> = Vec::new();
        let mut weights: Vec<f64> = Vec::new();
        let mut cell_gradient_weights: Vec<f64> = Vec::new();
        for u_cell in u_list {
            let Some(source_indices) = self.tree_lists.leaf_source_indices.get(u_cell) else {
                continue;
            };
            // Gather the cell's sources and their weights once, so that every block of
            // targets reads them from contiguous memory.
            sources.clear();
            sources.extend(
                source_indices
                    .iter()
                    .map(|&index| std::array::from_fn(|d| self.source_points[(index, d)])),
            );
            weights.clear();
            for &index in source_indices {
                weights.extend((0..nrhs).map(|rhs| source_values[(index, rhs)]));
            }
            if let Some(gradient_weights) = gradient_weights {
                cell_gradient_weights.clear();
                for &index in source_indices {
                    cell_gradient_weights
                        .extend((0..nrhs * D).map(|column| gradient_weights[(index, column)]));
                }
            }
            for ((indices, targets), sums) in cell_target_indices
                .chunks(B)
                .zip(&targets)
                .zip(sums.chunks_exact_mut(stride))
            {
                for (s, (source, weights)) in
                    sources.iter().zip(weights.chunks_exact(nrhs)).enumerate()
                {
                    // A source without a gradient weight, such as a value point among
                    // gradient points, takes the cheaper path below that needs one
                    // derivative less.
                    if gradient_weights.is_some()
                        && cell_gradient_weights[s * nrhs * D..(s + 1) * nrhs * D]
                            .iter()
                            .any(|&gradient_weight| gradient_weight != 0.0)
                    {
                        // The gradient weight term needs one more derivative of the kernel
                        // than the weight term: its gradient for values, its Hessian for
                        // gradients.
                        let source_gradient_weights =
                            &cell_gradient_weights[s * nrhs * D..(s + 1) * nrhs * D];
                        for t in 0..indices.len() {
                            let mut gradient = [0.0; D];
                            let mut hessian = [0.0; 9];
                            let (target, source) = (
                                faer::RowRef::from_slice(&targets[t]),
                                faer::RowRef::from_slice(source),
                            );
                            // Piecewise kernels are refused gradient weights, so there
                            // is no correction to evaluate here.
                            let value = if WITH_GRADS {
                                self.kernel.evaluate_value_gradient_hessian(
                                    target,
                                    source,
                                    &mut gradient,
                                    &mut hessian[..D * D],
                                )
                            } else {
                                self.kernel
                                    .evaluate_value_gradient(target, source, &mut gradient)
                            }
                            .expect("Kernel Hessian support was pre-checked");
                            for (rhs, sums) in sums.chunks_exact_mut(channels * B).enumerate() {
                                let w = weights[rhs];
                                let gradient_weight =
                                    &source_gradient_weights[rhs * D..(rhs + 1) * D];
                                let mut dot = 0.0;
                                for d in 0..D {
                                    dot += gradient[d] * gradient_weight[d];
                                }
                                sums[t] += value * w - dot;
                                if WITH_GRADS {
                                    for a in 0..D {
                                        let mut hessian_dot = 0.0;
                                        for b in 0..D {
                                            hessian_dot += hessian[a * D + b] * gradient_weight[b];
                                        }
                                        sums[(a + 1) * B + t] += gradient[a] * w - hessian_dot;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    // A source with neither a gradient weight nor a weight contributes nothing.
                    if gradient_weights.is_some() && weights.iter().all(|&weight| weight == 0.0) {
                        continue;
                    }
                    let mut values = [0.0; B];
                    let mut gradients = [[0.0; B]; D];
                    let mut evaluate_target = |t: usize| {
                        let target = &targets[t];
                        let mut gradient = [0.0; D];
                        // `CORRECTION` and `WITH_GRADS` are known when this is compiled,
                        // so each instance holds one of these calls only.
                        let (target, source) = (
                            faer::RowRef::from_slice(target),
                            faer::RowRef::from_slice(source),
                        );
                        let value = match (CORRECTION, WITH_GRADS) {
                            (false, false) => self.kernel.evaluate(target, source),
                            (false, true) => self
                                .kernel
                                .evaluate_value_gradient(target, source, &mut gradient)
                                .expect("Kernel gradient support was pre-checked"),
                            (true, false) => self.kernel.evaluate_correction(target, source),
                            (true, true) => self
                                .kernel
                                .evaluate_correction_value_gradient(target, source, &mut gradient)
                                .expect("Kernel gradient support was pre-checked"),
                        };
                        values[t] = value;
                        if WITH_GRADS {
                            for d in 0..D {
                                gradients[d][t] = gradient[d];
                            }
                        }
                    };
                    if indices.len() == B {
                        for t in 0..B {
                            evaluate_target(t);
                        }
                    } else {
                        for t in 0..indices.len() {
                            evaluate_target(t);
                        }
                    }
                    // Reuse each interaction across RHS; keep target lanes contiguous.
                    for (sums, &w) in sums.chunks_exact_mut(channels * B).zip(weights) {
                        for t in 0..B {
                            sums[t] += values[t] * w;
                            if WITH_GRADS {
                                for d in 0..D {
                                    sums[(d + 1) * B + t] += gradients[d][t] * w;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (indices, sums) in cell_target_indices.chunks(B).zip(sums.chunks_exact(stride)) {
            for rhs in 0..nrhs {
                for channel in 0..channels {
                    let column = if channel == 0 {
                        // Values are skipped when only gradients are wanted.
                        let Some(target_values_ref) = target_values_ref else {
                            continue;
                        };
                        target_values_ref.col(rhs)
                    } else {
                        target_gradients_ref
                            .expect("Gradient storage was pre-checked")
                            .col(rhs * D + channel - 1)
                    };
                    let ptr = column.as_ptr() as *mut f64;
                    // Parallel jobs write disjoint target-index chunks,
                    // including within a leaf.
                    for (t, &index) in indices.iter().enumerate() {
                        unsafe {
                            *ptr.add(index) += sums[(rhs * channels + channel) * B + t];
                        }
                    }
                }
            }
        }
    }

    /// Maps the local coefficients of a cell to the targets in the cell.
    fn local_to_particle<const WITH_GRADS: bool>(
        &self,
        leaf: &u64,
        chunk_target_indices: &[usize],
        target_points: EvaluationTargets,
        target_values_ref: Option<MatRef<f64>>,
        target_gradients_ref: Option<MatRef<f64>>,
    ) {
        let dims = self.dimensions as usize;
        let ngrad_cols = self.interpolation_order.pow(dims as u32);

        let mut point_locations_mat = Mat::<f64>::from_fn(
            chunk_target_indices.len(),
            target_points.dimensions(),
            |i, j| target_points.coordinate(chunk_target_indices[i], j),
        );

        let (cell_center, cell_length) =
            morton::get_center_length(*leaf, &self.center, self.radius, &self.dimensions);

        let cell_local_transfer = chebyshev::get_approximation_coefficients(
            self.interpolation_order,
            &mut point_locations_mat,
            &cell_center,
            &cell_length,
            &self.precompute_operators.polynomial_nodes,
            &(self.dimensions as usize),
            WITH_GRADS,
        );

        let grads = if WITH_GRADS {
            Some(
                cell_local_transfer
                    .gradients
                    .as_ref()
                    .expect("ValuesAndGradients mode requires gradient coefficients"),
            )
        } else {
            None
        };

        for j in 0..self.nrhs {
            let cell_column_index = self.tree_lists.key_to_index_map.get(leaf).unwrap()
                + j * self.tree_lists.tree.len();
            let local_coefficients = self.local_coefficients.col(cell_column_index);

            if let Some(target_values_ref) = target_values_ref {
                let local_target_values = &cell_local_transfer.values * &local_coefficients;

                unsafe {
                    let value_ptr = target_values_ref.col(j).as_ptr() as *mut f64;
                    chunk_target_indices
                        .iter()
                        .enumerate()
                        .for_each(|(coeff_idx, target_idx)| {
                            *value_ptr.add(*target_idx) += local_target_values[coeff_idx];
                        });
                }
            }

            if WITH_GRADS {
                let grads = grads.expect("ValuesAndGradients mode requires gradients");
                let target_gradients_ref = target_gradients_ref
                    .expect("ValuesAndGradients mode requires gradient storage");

                for d in 0..dims {
                    let col_start = ngrad_cols * d;
                    let local_grads = grads.subcols(col_start, ngrad_cols);
                    let local_target_grad = &local_grads * &local_coefficients;
                    let col = j * dims + d;

                    unsafe {
                        let grad_ptr = target_gradients_ref.col(col).as_ptr() as *mut f64;
                        chunk_target_indices.iter().enumerate().for_each(
                            |(coeff_idx, target_idx)| {
                                *grad_ptr.add(*target_idx) += local_target_grad[coeff_idx];
                            },
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FmmError, FmmParams, FmmTree, KernelFunction};
    use faer::{Mat, RowRef, mat};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::sync::Arc;

    struct TestKernel;

    impl KernelFunction for TestKernel {
        #[inline(always)]
        fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
            let mut dist = 0.0;
            for (t, s) in target.iter().zip(source.iter()) {
                let diff = t - s;
                dist += diff * diff;
            }
            -dist.sqrt()
        }
    }

    /// Ensure that evaluating at a target point outside the tree extents
    /// returns `FmmError::PointOutsideTree` instead of panicking.
    #[test]
    fn evaluate_returns_error_for_target_outside_extents() {
        // Single 1D source point inside [0.0, 1.0].
        let source_points = Arc::new(mat![[0.5]]);
        let accuracy = 1e-6;
        let kernel = TestKernel;
        let sparse_tree = false;
        // Explicit 1D extents: [xmin, xmax].
        let extents = Some(vec![0.0_f64, 1.0_f64]);

        let mut tree = FmmTree::new(source_points, accuracy, kernel, sparse_tree, extents, None);

        // Single RHS weight.
        let weights = mat![[1.0]];
        tree.set_weights(weights.as_ref(), None).unwrap();

        // Two targets: one inside extents, one clearly outside.
        let target_points = mat![[0.5], [10.0]];

        let result = tree.evaluate(weights.as_ref(), None, target_points.as_ref());

        match result {
            Err(FmmError::PointOutsideTree { point_index }) => {
                assert_eq!(point_index, 1);
            }
            other => panic!("Expected PointOutsideTree error, got {:?}", other),
        }
    }

    /// Ensure that separate trees built from the same inputs give bitwise identical results.
    #[test]
    fn evaluate_is_identical_across_trees_with_same_inputs() {
        let mut rng = StdRng::seed_from_u64(42);
        let num_points = 4000;
        let source_points = Arc::new(Mat::from_fn(num_points, 3, |_, _| {
            rng.random_range(-1.0..1.0)
        }));
        let weights = Mat::from_fn(num_points, 1, |_, _| rng.random_range(-1.0..1.0));
        // Evaluate at the sources, as RBF matvecs do; sparse trees omit cells without sources.
        let target_points = source_points.as_ref().clone();
        let accuracy = 1e-6;
        let params = FmmParams {
            max_points_per_cell: 32,
            ..FmmParams::new_defaults()
        };

        for sparse_tree in [true, false] {
            let evaluate_new_tree = || {
                let mut tree = FmmTree::new(
                    source_points.clone(),
                    accuracy,
                    TestKernel,
                    sparse_tree,
                    None,
                    Some(params),
                );
                tree.set_weights(weights.as_ref(), None).unwrap();
                tree.evaluate(weights.as_ref(), None, target_points.as_ref())
                    .unwrap()
            };

            let expected = evaluate_new_tree();
            for _ in 0..4 {
                let actual = evaluate_new_tree();
                for i in 0..expected.nrows() {
                    assert_eq!(
                        expected[(i, 0)].to_bits(),
                        actual[(i, 0)].to_bits(),
                        "sparse_tree={sparse_tree}, target {i}: {} != {}",
                        expected[(i, 0)],
                        actual[(i, 0)],
                    );
                }
            }
        }
    }
}
