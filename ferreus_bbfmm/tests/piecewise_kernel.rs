/////////////////////////////////////////////////////////////////////////////////////////////
//
// Tests the far field of a piecewise kernel that declares its breakpoint against direct
// summation.
//
// Created on: 10 Dec 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Verifies the far field of a piecewise kernel: values and gradients agree with direct
//! summation when the kernel declares its breakpoint, on a tree whose cells the
//! breakpoint cuts at several levels.

use faer::{Mat, RowRef};
use ferreus_bbfmm::{FmmParams, FmmTree, KernelFunction, M2LCompressionType};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::Arc;

/// Linear up to the breakpoint and `c (1 + s² r²)^(-3/2)` beyond it, joined so that the
/// value, slope and curvature are continuous. `DECLARED` says whether the kernel
/// declares that it is piecewise.
#[derive(Clone, Copy)]
struct TwoPiece<const DECLARED: bool> {
    breakpoint: f64,
}

impl<const DECLARED: bool> TwoPiece<DECLARED> {
    // The join is at s r = 1/2, where the outer formula has no curvature.
    fn s(&self) -> f64 {
        0.5 / self.breakpoint
    }

    fn outer_scale() -> f64 {
        0.625 * 1.25f64.powf(1.5)
    }

    /// Value and radial derivative over `r` of the inner formula.
    fn inner(&self, r: f64) -> (f64, f64) {
        (1.0 - 0.75 * self.s() * r, -0.75 * self.s() / r)
    }

    /// Value and radial derivative over `r` of the outer formula.
    fn outer(&self, r: f64) -> (f64, f64) {
        let t = 1.0 + (self.s() * r).powi(2);
        let c = Self::outer_scale();
        (c * t.powf(-1.5), -3.0 * c * self.s().powi(2) * t.powf(-2.5))
    }

    fn parts(&self, r: f64, correction: bool) -> (f64, f64) {
        let within = r <= self.breakpoint;
        let (inner, outer) = (self.inner(r.max(1e-300)), self.outer(r));
        match (correction, within) {
            (false, true) => inner,
            (false, false) => outer,
            (true, true) => (inner.0 - outer.0, inner.1 - outer.1),
            (true, false) => (0.0, 0.0),
        }
    }

    fn value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient: &mut [f64],
        correction: bool,
    ) -> f64 {
        let mut r2 = 0.0;
        for (d, (t, s)) in target.iter().zip(source.iter()).enumerate() {
            gradient[d] = t - s;
            r2 += (t - s) * (t - s);
        }
        let (value, slope_over_r) = self.parts(r2.sqrt(), correction);
        let factor = if r2 == 0.0 { 0.0 } else { slope_over_r };
        gradient.iter_mut().for_each(|g| *g *= factor);
        value
    }
}

impl<const DECLARED: bool> KernelFunction for TwoPiece<DECLARED> {
    const PIECEWISE: bool = DECLARED;

    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        self.value_gradient(target, source, &mut [0.0; 3], false)
    }

    fn evaluate_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        Some(self.value_gradient(target, source, gradient_out, false))
    }

    fn breakpoint(&self) -> f64 {
        self.breakpoint
    }

    fn evaluate_correction(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        self.value_gradient(target, source, &mut [0.0; 3], true)
    }

    fn evaluate_correction_value_gradient(
        &self,
        target: RowRef<f64>,
        source: RowRef<f64>,
        gradient_out: &mut [f64],
    ) -> Option<f64> {
        Some(self.value_gradient(target, source, gradient_out, true))
    }
}

/// Uniform points with dense clusters, so that the tree is adaptive.
fn clustered_points(rng: &mut StdRng, n: usize, margin: f64) -> Mat<f64> {
    let centres: Vec<[f64; 3]> = (0..8)
        .map(|_| std::array::from_fn(|_| rng.random_range(10.0..90.0)))
        .collect();
    Mat::from_fn(n, 3, |i, d| match i % 2 {
        0 => rng.random_range(margin..100.0 - margin),
        _ => centres[(i / 2) % 8][d] + rng.random_range(-2.0..2.0),
    })
}

/// Largest errors of the values and of the gradients against direct summation, relative
/// to the largest value and gradient.
fn errors<K: KernelFunction + Send + Sync + Copy>(
    kernel: K,
    compression: M2LCompressionType,
) -> (f64, f64) {
    let mut rng = StdRng::seed_from_u64(11);
    let (n, m, nrhs) = (6000, 400, 2);
    let points = Arc::new(clustered_points(&mut rng, n, 0.0));
    // Targets lie within the extents of the sources.
    let targets = clustered_points(&mut rng, m, 2.0);
    let weights = Mat::from_fn(n, nrhs, |_, _| rng.random_range(-1.0..1.0));

    let params = FmmParams {
        max_points_per_cell: 32,
        compression_type: compression,
        eval_chunk_size: 64,
        interpolation_order: Some(8),
    };
    // Empty cells are kept, so that targets away from the sources can be evaluated.
    let mut tree = FmmTree::new(points.clone(), 1e-6, kernel, false, None, Some(params));
    tree.set_weights(weights.as_ref(), None).unwrap();
    let (values, gradients) = tree
        .evaluate_with_gradients(weights.as_ref(), None, targets.as_ref())
        .unwrap();

    let mut direct_values = Mat::<f64>::zeros(m, nrhs);
    let mut direct_gradients = Mat::<f64>::zeros(m, nrhs * 3);
    let mut gradient = [0.0; 3];
    for i in 0..m {
        for j in 0..n {
            let value = kernel
                .evaluate_value_gradient(targets.row(i), points.row(j), &mut gradient)
                .unwrap();
            for rhs in 0..nrhs {
                direct_values[(i, rhs)] += weights[(j, rhs)] * value;
                for d in 0..3 {
                    direct_gradients[(i, rhs * 3 + d)] += weights[(j, rhs)] * gradient[d];
                }
            }
        }
    }

    (
        (&values - &direct_values).norm_max() / direct_values.norm_max(),
        (&gradients - &direct_gradients).norm_max() / direct_gradients.norm_max(),
    )
}

fn check(breakpoint: f64, compression: M2LCompressionType) {
    let (value_error, gradient_error) = errors(TwoPiece::<true> { breakpoint }, compression);
    let (plain_value_error, plain_gradient_error) =
        errors(TwoPiece::<false> { breakpoint }, compression);
    println!(
        "breakpoint {breakpoint} {compression:?}: values {value_error:.3e} (undeclared {plain_value_error:.3e}), gradients {gradient_error:.3e} (undeclared {plain_gradient_error:.3e})"
    );

    assert!(
        value_error < 1e-6,
        "breakpoint {breakpoint} {compression:?}: value error {value_error:.3e}"
    );
    assert!(
        gradient_error < 1e-4,
        "breakpoint {breakpoint} {compression:?}: gradient error {gradient_error:.3e}"
    );
    assert!(value_error <= plain_value_error && gradient_error <= plain_gradient_error);
}

#[test]
fn breakpoint_below_the_leaf_size() {
    check(2.0, M2LCompressionType::ACA);
}

#[test]
fn breakpoint_cuts_fine_cells() {
    check(6.0, M2LCompressionType::ACA);
}

#[test]
fn breakpoint_cuts_coarse_cells() {
    check(25.0, M2LCompressionType::ACA);
}

#[test]
fn breakpoint_cuts_coarse_cells_svd() {
    check(25.0, M2LCompressionType::SVD);
}

#[test]
fn breakpoint_cuts_coarse_cells_uncompressed() {
    check(25.0, M2LCompressionType::None);
}

#[test]
fn breakpoint_beyond_the_points() {
    check(400.0, M2LCompressionType::ACA);
}
