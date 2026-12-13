/////////////////////////////////////////////////////////////////////////////////////////////
//
// Tests interpolants fitted to gradients as well as values, by the direct and the iterative
// solvers.
//
// Created on: 12 Dec 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Gradient points: an interpolant fitted to gradients as well as values, by the direct
//! and the iterative solvers.

use faer::{Mat, mat};
use ferreus_rbf::{
    Coefficients, RBFInterpolator,
    config::{DDMParams, FmmParams, Params, SizePolicy},
    generate_random_points,
    interpolant_config::{
        Drift, FittingAccuracy, FittingAccuracyType, InterpolantSettings, RBFKernelType,
    },
};

/// A smooth field whose values and gradients the tests fit.
fn field(points: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = points.nrows();
    let f = |i: usize| {
        let (x, y, z) = (points[(i, 0)], points[(i, 1)], points[(i, 2)]);
        (
            (2.0 * x).sin() * (1.5 * y).cos() + z * z + 0.5 * z,
            [
                2.0 * (2.0 * x).cos() * (1.5 * y).cos(),
                -1.5 * (2.0 * x).sin() * (1.5 * y).sin(),
                2.0 * z + 0.5,
            ],
        )
    };
    (
        Mat::from_fn(n, 1, |i, _| f(i).0),
        Mat::from_fn(n, 3, |i, j| f(i).1[j]),
    )
}

fn fit(
    kernel: RBFKernelType,
    drift: Drift,
    num_points: usize,
    num_gradient_points: usize,
    params: Option<Params>,
) -> (RBFInterpolator, Mat<f64>, Mat<f64>) {
    let points = generate_random_points(num_points, 3, Some(3));
    let (values, _) = field(&points);
    let gradient_points = generate_random_points(num_gradient_points, 3, Some(7));
    let (_, gradients) = field(&gradient_points);

    let settings = InterpolantSettings::builder(kernel)
        .drift(drift)
        .base_range(0.5)
        .fitting_accuracy(FittingAccuracy {
            tolerance: 1e-6,
            tolerance_type: FittingAccuracyType::Absolute,
        })
        .build();
    let mut builder = RBFInterpolator::builder(points, values, settings)
        .gradient_points(gradient_points.clone(), gradients.clone());
    if let Some(params) = params {
        builder = builder.params(params);
    }
    (builder.build(), gradient_points, gradients)
}

fn assert_fits(
    rbfi: &RBFInterpolator,
    gradient_points: &Mat<f64>,
    gradients: &Mat<f64>,
    tolerance: f64,
    label: &str,
) {
    let fitted = rbfi.evaluate_at_source(true);
    let value_error = (&fitted - &rbfi.point_values).norm_max();
    assert!(
        value_error < tolerance,
        "{label}: value error {value_error:e}"
    );

    let (_, fitted) = rbfi.evaluate_with_gradients(gradient_points.as_ref());
    let gradient_error = (&fitted - gradients).norm_max();
    assert!(
        gradient_error < tolerance,
        "{label}: gradient error {gradient_error:e}"
    );
}

#[test]
fn direct_solve_fits_values_and_gradients() {
    for (kernel, drift) in [
        (RBFKernelType::Cubic, Drift::Linear),
        (RBFKernelType::Cubic, Drift::Quadratic),
    ] {
        let (rbfi, gradient_points, gradients) = fit(kernel, drift, 20, 40, None);
        let label = format!("{kernel:?} {drift:?}");
        assert_fits(&rbfi, &gradient_points, &gradients, 1e-7, &label);
    }
}

#[test]
fn single_value_point_anchors_the_interpolant() {
    let points = mat![[0.5, 0.5, 0.5]];
    let values = mat![[0.0]];
    let gradient_points = generate_random_points(60, 3, Some(7));
    let (_, gradients) = field(&gradient_points);
    let settings = InterpolantSettings::builder(RBFKernelType::Cubic).build();
    let rbfi = RBFInterpolator::builder(points, values, settings)
        .gradient_points(gradient_points.clone(), gradients.clone())
        .build();
    assert_fits(&rbfi, &gradient_points, &gradients, 1e-7, "anchor");
}

/// Solver parameters that force the FMM, the multi-level preconditioner and the FMM
/// evaluator for a system of a few thousand degrees of freedom.
fn iterative_params(kernel: RBFKernelType) -> Params {
    Params::builder(kernel)
        .naive_solve_threshold(0)
        .direct_eval_threshold(0)
        .ddm_params(DDMParams {
            leaf_threshold: 64,
            overlap_knn: 16,
            coarse_reduction_factor: 4,
            coarse_threshold: 200,
        })
        .fmm_params(FmmParams {
            max_points_per_cell: SizePolicy::Fixed(32),
            ..FmmParams::new_defaults(kernel)
        })
        .build()
}

#[test]
fn iterative_solve_fits_values_and_gradients() {
    for (kernel, drift) in [
        (RBFKernelType::Cubic, Drift::Linear),
        (RBFKernelType::Cubic, Drift::Quadratic),
    ] {
        let (rbfi, gradient_points, gradients) =
            fit(kernel, drift, 600, 800, Some(iterative_params(kernel)));
        let label = format!("{kernel:?} {drift:?}");
        assert_fits(&rbfi, &gradient_points, &gradients, 1e-4, &label);
    }
}

/// A few points among many gradient points are alone in the leaves of the
/// preconditioner, which cannot correct them there.
#[test]
fn iterative_solve_fits_a_few_values_among_gradients() {
    let kernel = RBFKernelType::Cubic;
    for num_points in [5, 20, 100] {
        let (rbfi, gradient_points, gradients) = fit(
            kernel,
            Drift::Linear,
            num_points,
            800,
            Some(iterative_params(kernel)),
        );
        let label = format!("{num_points} points");
        assert_fits(&rbfi, &gradient_points, &gradients, 1e-5, &label);
    }
}

#[test]
fn iterative_solve_matches_direct_solve() {
    let kernel = RBFKernelType::Cubic;
    let (iterative, _, _) = fit(
        kernel,
        Drift::Linear,
        1,
        900,
        Some(iterative_params(kernel)),
    );
    let direct_params = Params::builder(kernel)
        .naive_solve_threshold(usize::MAX)
        .direct_eval_threshold(usize::MAX)
        .build();
    let (direct, _, _) = fit(kernel, Drift::Linear, 1, 900, Some(direct_params));

    let targets = generate_random_points(200, 3, Some(11));
    let (values, gradients) = iterative.evaluate_with_gradients(targets.as_ref());
    let (expected_values, expected_gradients) = direct.evaluate_with_gradients(targets.as_ref());

    let value_error = (&values - &expected_values).norm_max();
    let gradient_error = (&gradients - &expected_gradients).norm_max();
    assert!(value_error < 1e-4, "value error {value_error:e}");
    assert!(gradient_error < 1e-3, "gradient error {gradient_error:e}");
}

#[test]
fn gradients_match_finite_differences() {
    let (rbfi, _, _) = fit(RBFKernelType::Cubic, Drift::Linear, 20, 40, None);
    let targets = generate_random_points(10, 3, Some(11));
    let (_, gradients) = rbfi.evaluate_with_gradients(targets.as_ref());

    let h = 1e-5;
    for axis in 0..3 {
        let shifted = |sign: f64| {
            Mat::from_fn(10, 3, |i, j| {
                targets[(i, j)] + if j == axis { sign * h } else { 0.0 }
            })
        };
        let difference = (rbfi.evaluate(shifted(1.0).as_ref())
            - rbfi.evaluate(shifted(-1.0).as_ref()))
            / (2.0 * h);
        for i in 0..10 {
            let error = (difference[(i, 0)] - gradients[(i, axis)]).abs();
            assert!(error < 1e-6, "axis {axis}, row {i}: {error:e}");
        }
    }
}

#[test]
fn save_and_load_model_keeps_gradient_points() {
    let (rbfi, gradient_points, gradients) = fit(RBFKernelType::Cubic, Drift::Linear, 20, 40, None);
    let path = std::env::temp_dir().join(format!(
        "ferreus_rbf_gradient_points_round_trip_{}.json",
        std::process::id()
    ));
    rbfi.save_model(&path).unwrap();
    let loaded = RBFInterpolator::load_model(&path, None).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_fits(&loaded, &gradient_points, &gradients, 1e-7, "loaded");
}

#[test]
fn load_model_accepts_the_previous_format_version() {
    let (rbfi, gradient_points, gradients) = fit(RBFKernelType::Cubic, Drift::Linear, 20, 40, None);
    let path = std::env::temp_dir().join(format!(
        "ferreus_rbf_gradient_points_previous_version_{}.json",
        std::process::id()
    ));
    rbfi.save_model(&path).unwrap();

    // A file of the previous version has the same fields, without the gradient ones
    // unless they were written by this version.
    let saved = std::fs::read_to_string(&path).unwrap();
    let previous = saved
        .replacen("\"version\":3", "\"version\":2", 1)
        .replacen("\"version\": 3", "\"version\": 2", 1);
    assert_ne!(
        saved, previous,
        "the version was not found in the saved model"
    );
    std::fs::write(&path, previous).unwrap();

    let loaded = RBFInterpolator::load_model(&path, None);
    let _ = std::fs::remove_file(&path);

    assert_fits(
        &loaded.unwrap(),
        &gradient_points,
        &gradients,
        1e-7,
        "previous version",
    );
}

fn copy_coefficients(rbfi: &RBFInterpolator) -> Coefficients {
    Coefficients {
        point_coefficients: rbfi.coefficients.point_coefficients.clone(),
        poly_coefficients: rbfi.coefficients.poly_coefficients.clone(),
        gradient_coefficients: rbfi.coefficients.gradient_coefficients.clone(),
    }
}

#[test]
fn from_coefficients_rebuilds_an_interpolant_with_gradient_points() {
    let (rbfi, gradient_points, _) = fit(RBFKernelType::Cubic, Drift::Linear, 20, 40, None);

    let settings = InterpolantSettings::builder(RBFKernelType::Cubic)
        .drift(Drift::Linear)
        .base_range(0.5)
        .build();
    let rebuilt = RBFInterpolator::from_coefficients(
        (*rbfi.points).clone(),
        copy_coefficients(&rbfi),
        rbfi.gradient_points.clone(),
        settings,
        None,
        None,
    );

    let targets = generate_random_points(50, 3, Some(11));
    for targets in [&targets, &gradient_points] {
        let (values, gradients) = rbfi.evaluate_with_gradients(targets.as_ref());
        let (rebuilt_values, rebuilt_gradients) = rebuilt.evaluate_with_gradients(targets.as_ref());
        let value_difference = (&values - &rebuilt_values).norm_max();
        let gradient_difference = (&gradients - &rebuilt_gradients).norm_max();
        assert!(
            value_difference < 1e-10,
            "value difference {value_difference:e}"
        );
        assert!(
            gradient_difference < 1e-10,
            "gradient difference {gradient_difference:e}"
        );
    }
}

#[test]
#[should_panic(expected = "must be given together")]
fn from_coefficients_refuses_gradient_coefficients_without_gradient_points() {
    let (rbfi, _, _) = fit(RBFKernelType::Cubic, Drift::Linear, 20, 40, None);

    let settings = InterpolantSettings::builder(RBFKernelType::Cubic)
        .drift(Drift::Linear)
        .build();
    RBFInterpolator::from_coefficients(
        (*rbfi.points).clone(),
        copy_coefficients(&rbfi),
        None,
        settings,
        None,
        None,
    );
}

#[test]
fn duplicate_gradient_points_are_removed() {
    let points = generate_random_points(20, 3, Some(3));
    let (values, _) = field(&points);
    let unique = generate_random_points(40, 3, Some(7));

    // Repeat the first three gradient points at the end.
    let gradient_points = Mat::from_fn(43, 3, |i, j| unique[(i % 40, j)]);
    let (_, gradients) = field(&gradient_points);

    let settings = InterpolantSettings::builder(RBFKernelType::Cubic)
        .drift(Drift::Linear)
        .fitting_accuracy(FittingAccuracy {
            tolerance: 1e-6,
            tolerance_type: FittingAccuracyType::Absolute,
        })
        .build();
    let rbfi = RBFInterpolator::builder(points, values, settings)
        .gradient_points(gradient_points.clone(), gradients.clone())
        .build();

    assert_eq!(rbfi.gradient_points.as_ref().unwrap().nrows(), 40);
    assert_eq!(rbfi.gradients.as_ref().unwrap().nrows(), 40);
    assert_fits(&rbfi, &gradient_points, &gradients, 1e-7, "duplicates");
}
