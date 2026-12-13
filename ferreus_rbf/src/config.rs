/////////////////////////////////////////////////////////////////////////////////////////////
//
// Declares configuration types for domain decomposition, FMM compression, and solver options.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Declares configuration types for domain decomposition, FMM compression, and solver options.
use crate::interpolant_config::RBFKernelType;
use ferreus_bbfmm::{self, M2LCompressionType};
use serde::{Deserialize, Serialize};

/// Controls whether a size is calculated automatically or provided by the user.
/// Auto calculates the size when the tree is built.
/// Fixed(n) uses the provided positive value without adjusting it.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Default)]
pub enum SizePolicy {
    #[default]
    Auto,
    Fixed(usize),
}

// Old saved models stored integers. Preserve them as explicit fixed sizes.
impl<'de> Deserialize<'de> for SizePolicy {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        enum Tagged {
            Auto,
            Fixed(usize),
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stored {
            Legacy(usize),
            Policy(Tagged),
        }
        match Stored::deserialize(deserializer)? {
            Stored::Policy(Tagged::Auto) => Ok(Self::Auto),
            Stored::Legacy(n) | Stored::Policy(Tagged::Fixed(n)) if n > 0 => Ok(Self::Fixed(n)),
            _ => Err(serde::de::Error::custom("fixed size must be positive")),
        }
    }
}

/// Parameters controlling construction of the **domain decomposition hierarchy**.
///
/// `ferreus_rbf` employs a *domain decomposition preconditioner* to accelerate
/// convergence of the iterative RBF solver. The algorithm recursively partitions
/// the input point cloud into a hierarchy of overlapping subdomains, within which
/// local RBF systems are solved directly and combined to form a global preconditioner.
///
/// This struct defines the key parameters governing how that
/// hierarchy is generated - for example, the number of points permitted per
/// leaf domain, how much overlap occurs between neighboring subdomains, and
/// the scale at which coarse levels are formed.
///
/// ### Intended Usage
/// This configuration is part of the public API mainly for **developers and
/// advanced users** who wish to experiment with or tune the decomposition
/// process. For example, increasing subdomain overlap or adding hierarchy
/// levels can improve convergence, but at the cost of additional work.
/// In general, the default values have been selected to provide
/// a robust trade-off between memory usage and solver performance across
/// a wide range of problem sizes.
///
/// ### Default Values
/// - `leaf_threshold`: `256`
/// - `overlap_knn`: `32`
/// - `coarse_reduction_factor`: `10`
/// - `coarse_threshold`: `2048`
#[derive(Clone, Copy, Debug)]
pub struct DDMParams {
    /// Target maximum number of internal points within a leaf domain.
    pub leaf_threshold: usize,

    /// Number of nearest neighbours of each internal point to query to find overlapping points.
    pub overlap_knn: usize,

    /// Maximum reduction factor between consecutive levels of the domain
    /// decomposition hierarchy.
    pub coarse_reduction_factor: usize,

    /// Maximum number of points in the coarsest level. Must be positive.
    pub coarse_threshold: usize,
}

impl Default for DDMParams {
    fn default() -> Self {
        DDMParams {
            leaf_threshold: 256,
            overlap_knn: 32,
            coarse_reduction_factor: 10,
            coarse_threshold: 2048,
        }
    }
}

/// Supported M2L operator compression methods.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq)]
pub enum FmmCompressionType {
    /// No compression is applied.
    None,

    /// A truncated Singular Value Decompositio (SVD) is
    /// performed on the M2L operators.
    SVD,

    /// Adaptive cross approximation (ACA) is performed on the M2L
    /// operators, followed by SVD recompression.
    ACA,
}

impl From<FmmCompressionType> for M2LCompressionType {
    fn from(value: FmmCompressionType) -> M2LCompressionType {
        match value {
            FmmCompressionType::None => M2LCompressionType::None,
            FmmCompressionType::SVD => M2LCompressionType::SVD,
            FmmCompressionType::ACA => M2LCompressionType::ACA,
        }
    }
}

#[doc = include_str!("../docs/params.md")]
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Params {
    /// Iterative solver to use when fitting the RBF system.
    #[serde(skip)]
    pub solver_type: Solvers,

    /// Parameters controlling domain decomposition preconditioning.
    #[serde(skip)]
    pub ddm_params: DDMParams,

    /// Parameters controlling the fast multipole method (FMM).
    pub fmm_params: FmmParams,

    /// Threshold below which the system is solved directly
    /// rather than using iterative methods.
    pub naive_solve_threshold: usize,

    /// Use direct evaluation when the source count is below this threshold.
    /// Defaults to 4096; zero disables direct evaluation. Independent of fitting.
    #[serde(default = "default_direct_eval_threshold")]
    pub direct_eval_threshold: usize,

    /// Maximum target points per direct-evaluation batch. Must be positive.
    /// Defaults to 128; independent of FMM chunk sizing.
    #[serde(default = "default_direct_eval_batch_size")]
    pub direct_eval_batch_size: usize,

    /// Whether to enforce uniqueness checks on the input dataset.
    pub test_unique: bool,
}

impl Params {
    /// Returns a new [`ParamsBuilder`] with defaults appropriate for
    /// the specified kernel type.
    pub fn builder(kernel_type: RBFKernelType) -> ParamsBuilder {
        ParamsBuilder::new(kernel_type)
    }
}

/// A convenience builder for constructing a [`Params`] instance
/// with parameters tailored to the selected kernel type.
///
/// The builder should be called via the [`Params::builder`] method.
///
/// See [`Params`] for details on each field.
#[derive(Debug, Clone)]
pub struct ParamsBuilder {
    pub solver_type: Solvers,
    pub ddm_params: DDMParams,
    pub fmm_params: FmmParams,
    pub naive_solve_threshold: usize,
    pub direct_eval_threshold: usize,
    pub direct_eval_batch_size: usize,
    pub test_unique: bool,
}

impl ParamsBuilder {
    /// Creates a new builder with defaults appropriate for the given kernel type.
    fn new(kernel_type: RBFKernelType) -> Self {
        Self {
            solver_type: Solvers::FGMRES,
            ddm_params: DDMParams::default(),
            fmm_params: FmmParams::new_defaults(kernel_type),
            naive_solve_threshold: 1500,
            direct_eval_threshold: default_direct_eval_threshold(),
            direct_eval_batch_size: default_direct_eval_batch_size(),
            test_unique: true,
        }
    }

    /// Sets the solver type.
    pub fn solver_type(mut self, solver_type: Solvers) -> Self {
        self.solver_type = solver_type;
        self
    }

    /// Sets the domain decomposition parameters.
    pub fn ddm_params(mut self, ddm_params: DDMParams) -> Self {
        self.ddm_params = ddm_params;
        self
    }

    /// Sets the FMM parameters.
    pub fn fmm_params(mut self, fmm_params: FmmParams) -> Self {
        self.fmm_params = fmm_params;
        self
    }

    /// Sets the threshold for switching to direct solves.
    pub fn naive_solve_threshold(mut self, naive_solve_threshold: usize) -> Self {
        self.naive_solve_threshold = naive_solve_threshold;
        self
    }

    /// Sets the source-count threshold for direct evaluation (zero forces FMM).
    pub fn direct_eval_threshold(mut self, direct_eval_threshold: usize) -> Self {
        self.direct_eval_threshold = direct_eval_threshold;
        self
    }

    /// Sets the positive target batch size for direct evaluation.
    pub fn direct_eval_batch_size(mut self, direct_eval_batch_size: usize) -> Self {
        self.direct_eval_batch_size = direct_eval_batch_size;
        self
    }

    /// Enables or disables uniqueness checks.
    pub fn test_unique(mut self, test_unique: bool) -> Self {
        self.test_unique = test_unique;
        self
    }

    /// Builds and returns a [`Params`] instance.
    pub fn build(self) -> Params {
        Params {
            solver_type: self.solver_type,
            ddm_params: self.ddm_params,
            fmm_params: self.fmm_params,
            naive_solve_threshold: self.naive_solve_threshold,
            direct_eval_threshold: self.direct_eval_threshold,
            direct_eval_batch_size: self.direct_eval_batch_size,
            test_unique: self.test_unique,
        }
    }
}

fn default_direct_eval_threshold() -> usize {
    4096
}

fn default_direct_eval_batch_size() -> usize {
    128
}

#[doc = include_str!("../docs/fmm_params.md")]
#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
pub struct FmmParams {
    /// Accuracy of the far-field approximation, from which the interpolation order is chosen.
    /// `None` measures the order used for fitting (its sampled matvec error must be within
    /// the fitting tolerance / 10) and evaluates with the higher of that order and the order
    /// for an accuracy of the fitting tolerance / 100 (that accuracy alone when no order was
    /// measured), both in the units of the data values.
    pub accuracy: Option<f64>,

    /// Maximum number of points per cell before it is subdivided.
    /// For fitting, Auto uses max(256, the largest power of two <= interpolation_order^dimensions).
    /// For evaluation, Auto uses 256. Fixed(n) uses the provided positive limit for both.
    pub max_points_per_cell: SizePolicy,

    /// Whether to compress multipole-to-local (M2L) operators using ACA
    /// with truncated SVD.
    pub compression_type: FmmCompressionType,

    /// Number of target points to evaluate in each FMM chunk.
    pub eval_chunk_size: usize,
}

impl FmmParams {
    /// Converts to the backend parameters. `fitting_interpolation_order` is the order of a
    /// tree built for fitting: it sizes the leaves and fixes the order. `None` (evaluation)
    /// leaves the backend to choose the order from the accuracy.
    pub(crate) fn to_bbfmm_params(
        self,
        dimensions: usize,
        fitting_interpolation_order: Option<usize>,
    ) -> ferreus_bbfmm::FmmParams {
        let max_points_per_cell = match (self.max_points_per_cell, fitting_interpolation_order) {
            (SizePolicy::Auto, Some(interpolation_order)) => {
                let nodes = interpolation_order.saturating_pow(dimensions as u32).max(1);
                256.max(1usize << nodes.ilog2())
            }
            (SizePolicy::Auto, None) => 256,
            (SizePolicy::Fixed(n), _) => {
                assert!(n > 0, "fixed leaf capacity must be positive");
                n
            }
        };
        ferreus_bbfmm::FmmParams {
            max_points_per_cell,
            compression_type: self.compression_type.into(),
            eval_chunk_size: self.eval_chunk_size,
            interpolation_order: fitting_interpolation_order,
        }
    }

    /// Returns a new [`FmmParams`] populated with defaults appropriate for
    /// the given kernel type.
    pub fn new_defaults(_kernel_type: RBFKernelType) -> Self {
        Self {
            accuracy: None,
            max_points_per_cell: SizePolicy::Auto,
            compression_type: FmmCompressionType::ACA,
            eval_chunk_size: 1024,
        }
    }
}

/// Enum for the available iterative solvers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum Solvers {
    /// Domain Decomposition solver.
    DDM,

    /// Flexible generalised minimal residual method (FGMRES) solver.
    FGMRES,
}

impl Default for Solvers {
    fn default() -> Self {
        Solvers::FGMRES
    }
}
