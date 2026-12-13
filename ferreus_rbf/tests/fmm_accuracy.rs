/////////////////////////////////////////////////////////////////////////////////////////////
//
// Tests that the default FMM settings meet the fitting tolerance and agree with direct
// evaluation.
//
// Created on: 10 Dec 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Verifies that the default FMM settings (a measured fitting order, which the evaluator
//! reuses) are sufficient for the solver to meet the
//! fitting tolerance, and for the FMM evaluator to agree with direct evaluation of the
//! same coefficients.

use faer::Mat;
use ferreus_rbf::{
    RBFInterpolator,
    config::Params,
    interpolant_config::{
        FittingAccuracy, FittingAccuracyType, InterpolantSettings, RBFKernelType, SpheroidalOrder,
    },
};
use rand::{Rng, SeedableRng, rngs::StdRng};

const NUM_POINTS: usize = 3000;
const NUM_TARGETS: usize = 500;
const DOMAIN: f64 = 100.0;
const TOLERANCE: f64 = 0.01;

fn random_points(rng: &mut StdRng, n: usize) -> Mat<f64> {
    Mat::from_fn(n, 3, |_, _| rng.random_range(0.0..DOMAIN))
}

fn smooth_values(points: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(points.nrows(), 1, |i, _| {
        let (x, y, z) = (points[(i, 0)], points[(i, 1)], points[(i, 2)]);
        10.0 * (x / 25.0).sin() * (y / 30.0).cos() + z / 20.0
    })
}

fn max_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    (0..a.nrows())
        .map(|i| (a[(i, 0)] - b[(i, 0)]).abs())
        .fold(0.0, f64::max)
}

/// Fits with the FMM (the point count is above the naive solve threshold), then compares:
/// - the true misfit at the sources, evaluated directly, against the fitting tolerance;
/// - the FMM evaluator against direct evaluation at off-source targets.
fn check_fmm_accuracy(settings: InterpolantSettings) {
    let mut rng = StdRng::seed_from_u64(42);
    let points = random_points(&mut rng, NUM_POINTS);
    let values = smooth_values(&points);
    let targets = random_points(&mut rng, NUM_TARGETS);

    let params = Params::builder(settings.kernel_type)
        .direct_eval_threshold(0)
        .build();
    assert!(NUM_POINTS > params.naive_solve_threshold);

    let mut rbfi = RBFInterpolator::builder(points, values.clone(), settings)
        .params(params)
        .build();

    let fmm_targets = rbfi.evaluate(targets.as_ref());

    rbfi.params.direct_eval_threshold = usize::MAX;
    let direct_sources = rbfi.evaluate_at_source(false);
    let direct_targets = rbfi.evaluate(targets.as_ref());

    // The solver stops once the FMM residual is within the tolerance, so the true residual
    // may exceed it by the FMM error, which the default accuracy keeps to about a tenth.
    let misfit = max_abs_diff(&direct_sources, &values);
    assert!(
        misfit <= 1.1 * TOLERANCE,
        "{:?}: true misfit {misfit:.3e} exceeds the fitting tolerance {TOLERANCE:.0e}",
        settings.kernel_type
    );

    let fmm_error = max_abs_diff(&fmm_targets, &direct_targets);
    assert!(
        fmm_error <= TOLERANCE / 10.0,
        "{:?}: FMM evaluation error {fmm_error:.3e} exceeds {:.0e}",
        settings.kernel_type,
        TOLERANCE / 10.0
    );
}

fn fitting_accuracy() -> FittingAccuracy {
    FittingAccuracy {
        tolerance: TOLERANCE,
        tolerance_type: FittingAccuracyType::Absolute,
    }
}

#[test]
fn linear_fmm_meets_fitting_tolerance() {
    let settings = InterpolantSettings::builder(RBFKernelType::Linear)
        .fitting_accuracy(fitting_accuracy())
        .build();
    check_fmm_accuracy(settings);
}

#[test]
fn spheroidal_fmm_meets_fitting_tolerance() {
    let settings = InterpolantSettings::builder(RBFKernelType::Spheroidal)
        .fitting_accuracy(fitting_accuracy())
        .spheroidal_order(SpheroidalOrder::Three)
        .base_range(50.0)
        .total_sill(1.0)
        .build();
    check_fmm_accuracy(settings);
}
