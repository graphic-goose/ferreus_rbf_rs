/////////////////////////////////////////////////////////////////////////////////////////////
//
// Declares the kernel evaluation trait used by BBFMM for black-box kernel functions.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use faer::RowRef;

/// How a kernel scales when every distance is multiplied by a factor `λ > 0`.
///
/// The far-field (M2L) operators of a homogeneous kernel differ between tree levels only
/// by these factors, so they are computed once, at the coarsest interaction level, and
/// scaled for the finer levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Homogeneity {
    /// `φ(λr) = λ^degree φ(r)`, for example `r` (degree 1) and `r³` (degree 3).
    Homogeneous { degree: i32 },

    /// `φ(λr) = λ^degree φ(r) + λ^degree ln(λ) r^degree`, for example `r² ln r`
    /// (degree 2). `degree` must be even, so that `r^degree` is a polynomial in the
    /// coordinates and its operator is exactly low rank.
    LogHomogeneous { degree: i32 },
}

/// Evaluates a kernel function between a target and source point.
///
/// Implementors define how the kernel is computed given two
/// [`faer::RowRef<f64>`](https://docs.rs/faer/latest/faer/row/type.RowRef.html)
/// arguments representing the target and source locations. This interface
/// supports 1D–3D inputs without requiring separate traits.
pub trait KernelFunction {
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64;

    /// Optionally evaluates both value and gradient in a single call.
    ///
    /// Returns `None` if the kernel does not support gradients.
    #[inline(always)]
    fn evaluate_value_gradient(
        &self,
        _target: RowRef<f64>,
        _source: RowRef<f64>,
        _gradient_out: &mut [f64],
    ) -> Option<f64> {
        None
    }

    /// Optionally evaluates the value, gradient and Hessian with respect to the target
    /// in a single call. `hessian_out` holds `D * D` entries in row-major order.
    ///
    /// Required for sources with gradient weights (see
    /// [`FmmTree::set_weights`](crate::FmmTree::set_weights)),
    /// which assume a kernel of the difference `target - source` only. Piecewise kernels
    /// are not supported with gradient weights.
    ///
    /// Returns `None` if the kernel does not support Hessians.
    #[inline(always)]
    fn evaluate_value_gradient_hessian(
        &self,
        _target: RowRef<f64>,
        _source: RowRef<f64>,
        _gradient_out: &mut [f64],
        _hessian_out: &mut [f64],
    ) -> Option<f64> {
        None
    }

    /// Number of branches of a piecewise kernel.
    ///
    /// The interpolation order is chosen from the requested accuracy at the coarsest
    /// interaction level, using the least accurate branch. A kernel whose behaviour at
    /// shorter distances differs from its far field (for example, linear near the
    /// origin and decaying further out) can expose each piece as a branch, so that the
    /// order also covers the finer levels. Defaults to a single branch.
    #[inline(always)]
    fn num_branches(&self) -> usize {
        1
    }

    /// Evaluates one branch of a piecewise kernel, extended to all distances.
    ///
    /// Defaults to [`KernelFunction::evaluate`].
    #[inline(always)]
    fn evaluate_branch(&self, _branch: usize, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        self.evaluate(target, source)
    }

    /// Whether the kernel is piecewise: [`KernelFunction::evaluate`] follows one smooth
    /// formula up to the distance [`KernelFunction::breakpoint`] and another beyond it.
    ///
    /// The far field of such a kernel is not smooth for two cells that the breakpoint
    /// cuts, that is, cells with points both closer together and further apart than
    /// it. The FMM approximates the kernel's outer formula, continued to all distances,
    /// for those cells instead, and adds
    /// [`KernelFunction::evaluate_correction`] separately. A kernel that sets this must
    /// depend on distance only, and implement the three methods below.
    const PIECEWISE: bool = false;

    /// Distance, in the coordinates of the points, at which a piecewise kernel changes
    /// formula.
    #[inline(always)]
    fn breakpoint(&self) -> f64 {
        f64::INFINITY
    }

    /// The kernel minus its outer formula continued to all distances: the difference of
    /// the two formulas within the breakpoint, and zero beyond it.
    #[inline(always)]
    fn evaluate_correction(&self, _target: RowRef<f64>, _source: RowRef<f64>) -> f64 {
        0.0
    }

    /// [`KernelFunction::evaluate_correction`] with its gradient with respect to the
    /// target.
    ///
    /// Returns `None` if the kernel does not support gradients.
    #[inline(always)]
    fn evaluate_correction_value_gradient(
        &self,
        _target: RowRef<f64>,
        _source: RowRef<f64>,
        _gradient_out: &mut [f64],
    ) -> Option<f64> {
        None
    }

    /// How the kernel scales with distance, if it is homogeneous (see [`Homogeneity`]).
    ///
    /// Returning `Some` lets the FMM compute the M2L operators for a single tree level
    /// and scale them for the others, which saves precomputation time and memory. The
    /// scaling must hold exactly for every distance, including any constant factors in
    /// the kernel. Defaults to `None`: operators are computed for every level.
    #[inline(always)]
    fn homogeneity(&self) -> Option<Homogeneity> {
        None
    }
}
