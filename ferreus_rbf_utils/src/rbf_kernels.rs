/////////////////////////////////////////////////////////////////////////////////////////////
//
// Implements the concrete RBF kernel functions and their faer-compatible evaluations.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use crate::{
    KernelFromParams, KernelParams,
    constants::{
        SPHEROIDAL_CONSTANTS_FIVE, SPHEROIDAL_CONSTANTS_NINE, SPHEROIDAL_CONSTANTS_SEVEN,
        SPHEROIDAL_CONSTANTS_THREE, SpheroidalConstants,
    },
    utils::{distance_sq, fill_diff_and_distance_sq, scale_in_place},
};
use faer::RowRef;
use ferreus_bbfmm::{Homogeneity, KernelFunction};
use std::marker::PhantomData;

/// Linear RBF kernel with `phi(r) = -r`.
#[derive(Clone, Debug, Copy)]
pub struct LinearRbfKernel;

impl LinearRbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        -r
    }
}

impl KernelFunction for LinearRbfKernel {
    #[inline(always)]
    fn homogeneity(&self) -> Option<Homogeneity> {
        Some(Homogeneity::Homogeneous { degree: 1 })
    }

    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }

    #[inline(always)]
    fn evaluate_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        let r2 = fill_diff_and_distance_sq(target, source, gradient_out);
        if r2 <= f64::EPSILON {
            gradient_out.fill(0.0);
            return Some(-r2.sqrt());
        }

        let r = r2.sqrt();
        scale_in_place(gradient_out, -1.0 / r);
        Some(-r)
    }
}

impl KernelFromParams for LinearRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        LinearRbfKernel
    }
}

/// Thin plate spline RBF kernel with `phi(r) = r^2 log r`.
#[derive(Clone, Debug, Copy)]
pub struct ThinPlateSplineRbfKernel;

impl ThinPlateSplineRbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        match r.abs() < f64::EPSILON {
            true => 0.0,
            false => r.powi(2) * r.ln(),
        }
    }
}

impl KernelFunction for ThinPlateSplineRbfKernel {
    #[inline(always)]
    fn homogeneity(&self) -> Option<Homogeneity> {
        Some(Homogeneity::LogHomogeneous { degree: 2 })
    }

    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }

    #[inline(always)]
    fn evaluate_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        let r2 = fill_diff_and_distance_sq(target, source, gradient_out);

        if r2 <= f64::EPSILON {
            gradient_out.fill(0.0);
            return Some(0.0);
        }

        let r = r2.sqrt();
        let factor = 2.0 * r.ln() + 1.0;
        scale_in_place(gradient_out, factor);
        Some(r2 * r.ln())
    }
}

impl KernelFromParams for ThinPlateSplineRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        ThinPlateSplineRbfKernel
    }
}

/// Cubic RBF kernel with `phi(r) = r^3`.
#[derive(Clone, Debug, Copy)]
pub struct CubicRbfKernel;

impl CubicRbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        r.powi(3)
    }
}

impl KernelFunction for CubicRbfKernel {
    #[inline(always)]
    fn homogeneity(&self) -> Option<Homogeneity> {
        Some(Homogeneity::Homogeneous { degree: 3 })
    }

    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }

    #[inline(always)]
    fn evaluate_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        let r2 = fill_diff_and_distance_sq(target, source, gradient_out);

        if r2 <= f64::EPSILON {
            gradient_out.fill(0.0);
            return Some(0.0);
        }

        let r = r2.sqrt();
        let factor = 3.0 * r;
        scale_in_place(gradient_out, factor);
        Some(r2 * r)
    }

    #[inline(always)]
    fn evaluate_value_gradient_hessian(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Option<f64> {
        let r2 = fill_diff_and_distance_sq(target, source, gradient_out);

        if r2 <= f64::EPSILON {
            gradient_out.fill(0.0);
            hessian_out.fill(0.0);
            return Some(0.0);
        }

        // The Hessian of r^3 is 3 r I + (3 / r) d d^T for the difference d.
        let r = r2.sqrt();
        let factor = 3.0 * r;
        let outer = 3.0 / r;
        let dims = gradient_out.len();
        for a in 0..dims {
            for b in 0..dims {
                let identity = if a == b { factor } else { 0.0 };
                hessian_out[a * dims + b] = identity + outer * gradient_out[a] * gradient_out[b];
            }
        }
        scale_in_place(gradient_out, factor);
        Some(r2 * r)
    }
}

impl KernelFromParams for CubicRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        CubicRbfKernel
    }
}

/// Compile-time specification for a spheroidal kernel order and its tuned constants.
pub trait SpheroidalSpec {
    const POW: i32; // 1 for order=3, 2 for order=5, 3 for order=7, 4 for order=9
    fn constants() -> &'static SpheroidalConstants;
}

#[doc(hidden)]
#[derive(Copy, Clone, Debug)]
pub struct Order3;

#[doc(hidden)]
#[derive(Copy, Clone, Debug)]
pub struct Order5;

#[doc(hidden)]
#[derive(Copy, Clone, Debug)]
pub struct Order7;

#[doc(hidden)]
#[derive(Copy, Clone, Debug)]
pub struct Order9;

impl SpheroidalSpec for Order3 {
    const POW: i32 = 1;
    #[inline(always)]
    fn constants() -> &'static SpheroidalConstants {
        &SPHEROIDAL_CONSTANTS_THREE
    }
}
impl SpheroidalSpec for Order5 {
    const POW: i32 = 2;
    #[inline(always)]
    fn constants() -> &'static SpheroidalConstants {
        &SPHEROIDAL_CONSTANTS_FIVE
    }
}
impl SpheroidalSpec for Order7 {
    const POW: i32 = 3;
    #[inline(always)]
    fn constants() -> &'static SpheroidalConstants {
        &SPHEROIDAL_CONSTANTS_SEVEN
    }
}
impl SpheroidalSpec for Order9 {
    const POW: i32 = 4;
    #[inline(always)]
    fn constants() -> &'static SpheroidalConstants {
        &SPHEROIDAL_CONSTANTS_NINE
    }
}

/// Spheroidal RBF kernel, parameterised by a compile-time order specification.
#[derive(Clone, Debug, Copy)]
pub struct SpheroidalRbfKernel<S: SpheroidalSpec> {
    // user inputs
    pub base_range: f64,
    pub partial_sill: f64,

    // derived (computed once)
    s2: f64,         // s^2
    ip2: f64,        // (inflexion_point)^2
    near_slope: f64, // partial_sill * linear_slope * s
    far_coef: f64,   // partial_sill * inv_y_intercept
    _spec: core::marker::PhantomData<S>,
}

impl<S: SpheroidalSpec> SpheroidalRbfKernel<S> {
    #[inline(always)]
    pub fn new(base_range: f64, partial_sill: f64) -> Self {
        let c = S::constants();
        let s = c.range_scaling / base_range;
        let (s2, ip2) = (s * s, c.inflexion_point * c.inflexion_point);
        let near_slope = partial_sill * c.linear_slope * s;
        let far_coef = partial_sill * c.inv_y_intercept;
        Self {
            base_range,
            partial_sill,
            s2,
            ip2,
            near_slope,
            far_coef,
            _spec: PhantomData,
        }
    }

    #[inline(always)]
    pub fn eval_r2(&self, r2: f64) -> f64 {
        let sr2 = self.s2 * r2;
        if sr2 <= self.ip2 {
            self.eval_near_r2(r2)
        } else {
            self.eval_far_r2(r2)
        }
    }

    /// Near branch: partial_sill - near_slope * r
    #[inline(always)]
    fn eval_near_r2(&self, r2: f64) -> f64 {
        let r = r2.sqrt();
        self.partial_sill - self.near_slope * r
    }

    /// Far branch: far_coef / (t^POW * sqrt(t)),  t = 1 + (s r)^2
    #[inline(always)]
    fn eval_far_r2(&self, r2: f64) -> f64 {
        let t = 1.0 + self.s2 * r2;
        self.far_coef / (t.powi(S::POW) * t.sqrt())
    }

    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        let r2 = r * r;
        self.eval_r2(r2)
    }
}

impl<S: SpheroidalSpec> KernelFunction for SpheroidalRbfKernel<S> {
    /// The near and far branches join at [`KernelFunction::breakpoint`].
    const PIECEWISE: bool = true;

    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r2 = distance_sq(target, source);
        self.eval_r2(r2)
    }

    /// The near (linear) and far (IMQ) branches. At the coarsest interaction
    /// level only the far branch applies, but the near branch is the least accurate.
    #[inline(always)]
    fn num_branches(&self) -> usize {
        2
    }

    #[inline(always)]
    fn evaluate_branch(&self, branch: usize, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r2 = distance_sq(target, source);
        match branch {
            0 => self.eval_near_r2(r2),
            _ => self.eval_far_r2(r2),
        }
    }

    /// The join of the near and far branches: the scaled inflexion point.
    #[inline(always)]
    fn breakpoint(&self) -> f64 {
        (self.ip2 / self.s2).sqrt()
    }

    #[inline(always)]
    fn evaluate_correction(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r2 = distance_sq(target, source);
        if self.s2 * r2 <= self.ip2 {
            self.eval_near_r2(r2) - self.eval_far_r2(r2)
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn evaluate_correction_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        let r2 = fill_diff_and_distance_sq(target, source, gradient_out);
        let sr2 = self.s2 * r2;
        if sr2 > self.ip2 || r2 <= f64::EPSILON {
            gradient_out.fill(0.0);
            return Some(if sr2 > self.ip2 {
                0.0
            } else {
                self.eval_near_r2(r2) - self.eval_far_r2(r2)
            });
        }
        // Radial derivative over r of the near branch minus that of the far branch.
        let p = S::POW as f64 + 0.5;
        let far_value = self.eval_far_r2(r2);
        let near = -self.near_slope / r2.sqrt();
        let far = -2.0 * p * self.s2 * far_value / (1.0 + sr2);
        scale_in_place(gradient_out, near - far);
        Some(self.eval_near_r2(r2) - far_value)
    }

    #[inline(always)]
    fn evaluate_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        let r2 = fill_diff_and_distance_sq(target, source, gradient_out);

        if r2 <= f64::EPSILON {
            gradient_out.fill(0.0);
            return Some(self.eval_r2(r2));
        }

        let sr2 = self.s2 * r2;
        if sr2 <= self.ip2 {
            let inv_r = 1.0 / r2.sqrt();
            let factor = -self.near_slope * inv_r;
            scale_in_place(gradient_out, factor);
            return Some(self.eval_r2(r2));
        }

        // The far branch is far_coef * t^-p with t = 1 + (s r)^2, so its radial
        // derivative over r is -2 p s^2 times the value over t.
        let p = S::POW as f64 + 0.5;
        let value = self.eval_far_r2(r2);
        let factor = -2.0 * p * self.s2 * value / (1.0 + sr2);
        scale_in_place(gradient_out, factor);
        Some(value)
    }
}

impl<S: SpheroidalSpec> KernelFromParams for SpheroidalRbfKernel<S> {
    #[inline(always)]
    fn from_params(p: &KernelParams) -> Self {
        Self::new(p.base_range, p.partial_sill)
    }
}

/// Order-3 spheroidal RBF kernel type alias.
pub type Spheroidal3RbfKernel = SpheroidalRbfKernel<Order3>;
/// Order-5 spheroidal RBF kernel type alias.
pub type Spheroidal5RbfKernel = SpheroidalRbfKernel<Order5>;
/// Order-7 spheroidal RBF kernel type alias.
pub type Spheroidal7RbfKernel = SpheroidalRbfKernel<Order7>;
/// Order-9 spheroidal RBF kernel type alias.
pub type Spheroidal9RbfKernel = SpheroidalRbfKernel<Order9>;

/// WendlandsC2 RBF kernel.
#[derive(Clone, Debug, Copy)]
pub struct WendlandsC2RbfKernel;

impl WendlandsC2RbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        match r < 1.0 {
            true => {
                let v = 1.0 - r;
                (v * v * v * v) * (4.0 * r + 1.0)
            }
            false => 0.0,
        }
    }
}

impl KernelFunction for WendlandsC2RbfKernel {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }
}

impl KernelFromParams for WendlandsC2RbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        WendlandsC2RbfKernel
    }
}

/// Spherical RBF kernel.
#[derive(Clone, Debug, Copy)]
pub struct SphericalRbfKernel;

impl SphericalRbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        match r < 1.0 {
            true => 1.0 - r * (1.5 - 0.5 * r * r),
            false => 0.0,
        }
    }
}

impl KernelFunction for SphericalRbfKernel {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }
}

impl KernelFromParams for SphericalRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        SphericalRbfKernel
    }
}

/// Exponential RBF kernel.
#[derive(Clone, Debug, Copy)]
pub struct ExponentialRbfKernel;

impl ExponentialRbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        (-3.0 * r).exp()
    }
}

impl KernelFunction for ExponentialRbfKernel {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }
}

impl KernelFromParams for ExponentialRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        ExponentialRbfKernel
    }
}

/// Gaussian RBF kernel.
#[derive(Clone, Debug, Copy)]
pub struct GaussianRbfKernel;

impl GaussianRbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        (-3.0 * r * r).exp()
    }
}

impl KernelFunction for GaussianRbfKernel {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }
}

impl KernelFromParams for GaussianRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        GaussianRbfKernel
    }
}

/// Cubic RBF kernel as defined by Chiles, Delfiner (1999).
#[derive(Clone, Debug, Copy)]
pub struct Cubic2RbfKernel;

impl Cubic2RbfKernel {
    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        match r < 1.0 {
            true => {
                let d2 = r * r;
                let d3 = d2 * r;
                let d5 = d3 * d2;
                let d7 = d5 * d2;
                1.0 - 7.0 * d2 + 8.75 * d3 - 3.5 * d5 + 0.75 * d7
            }
            false => 0.0,
        }
    }
}

impl KernelFunction for Cubic2RbfKernel {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }
}

impl KernelFromParams for Cubic2RbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        Cubic2RbfKernel
    }
}

/// Inverse Multiquadratic RBF kernel.
///
/// Kernel decay is scaled to ~align with other kernels.
#[derive(Clone, Debug, Copy)]
pub struct InverseMultiquadraticRbfKernel;

impl InverseMultiquadraticRbfKernel {
    const KM_SQ: f64 = 42.25; // 6.5 ^ 2

    #[inline(always)]
    pub fn phi(&self, r: f64) -> f64 {
        1.0 / (1.0 + r * r * Self::KM_SQ).sqrt()
    }
}

impl KernelFunction for InverseMultiquadraticRbfKernel {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = crate::get_distance(target, source);
        self.phi(r)
    }
}

impl KernelFromParams for InverseMultiquadraticRbfKernel {
    #[inline(always)]
    fn from_params(_: &KernelParams) -> Self {
        InverseMultiquadraticRbfKernel
    }
}
