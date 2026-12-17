/////////////////////////////////////////////////////////////////////////////////////////////
//
// Tests interpolators that are restored from a saved model or from solved coefficients.
//
// Created on: 17 Dec 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Interpolators restored from a saved model or from solved coefficients evaluate as the
//! fitted interpolator did.

use faer::Mat;
use ferreus_rbf::{
    Coefficients, ModelIOError, RBFInterpolator,
    config::Params,
    generate_random_points,
    interpolant_config::{
        Drift, FittingAccuracy, FittingAccuracyType, InterpolantSettings, RBFKernelType,
    },
};

/// Version 0.3 fitted spheroidal models with the total sill instead of the partial sill. The
/// two are the same without a nugget.
#[test]
fn load_model_rejects_only_spheroidal_models_with_a_nugget_from_v0_3() {
    let points = generate_random_points(50, 3, Some(1));
    let (values, _) = field(&points, 1.0);
    let targets = generate_random_points(10, 3, Some(2));

    for (kernel_type, nugget, accepted) in [
        (RBFKernelType::Spheroidal, 0.2, false),
        (RBFKernelType::Spheroidal, 0.0, true),
        (RBFKernelType::Linear, 0.2, true),
    ] {
        let settings = InterpolantSettings::builder(kernel_type)
            .nugget(nugget)
            .build();
        let rbfi = RBFInterpolator::builder(points.clone(), values.clone(), settings).build();
        let expected = rbfi.evaluate(targets.as_ref());
        let check = |loaded: &RBFInterpolator| {
            let difference = (loaded.evaluate(targets.as_ref()) - &expected).norm_max();
            assert!(
                difference < 1e-12,
                "{kernel_type:?}: difference {difference:e}"
            );
        };

        let path = std::env::temp_dir().join(format!(
            "ferreus_rbf_restored_models_{}.json",
            std::process::id()
        ));
        rbfi.save_model(&path).unwrap();
        let current = RBFInterpolator::load_model(&path, None);

        // Version 0.3 wrote version 2.
        let saved = std::fs::read_to_string(&path).unwrap();
        let previous = saved.replacen("\"version\": 3", "\"version\": 2", 1);
        assert_ne!(saved, previous, "the version was not found");
        std::fs::write(&path, previous).unwrap();
        let previous = RBFInterpolator::load_model(&path, None);
        let _ = std::fs::remove_file(&path);

        check(&current.unwrap());
        match previous {
            Ok(loaded) => {
                assert!(accepted, "{kernel_type:?} with nugget {nugget} was loaded");
                check(&loaded);
            }
            Err(error) => {
                assert!(!accepted, "{kernel_type:?} with nugget {nugget}: {error}");
                assert!(matches!(
                    error,
                    ModelIOError::VersionMismatch { found: 2, .. }
                ));
                assert!(error.to_string().contains("must be fitted again"));
            }
        }
    }
}

/// Version 0.3 did not save the interpolation order, and the order for the accuracy alone is
/// too low for large values.
#[test]
fn load_model_measures_the_order_missing_from_v0_3_models() {
    const TOLERANCE: f64 = 1e-6;
    const ORDER_KEY: &str = "\"fitted_interpolation_order\": ";
    let order = |json: &str| -> String {
        let start = json.find(ORDER_KEY).expect("no order field") + ORDER_KEY.len();
        json[start..]
            .chars()
            .take_while(|c| c.is_alphanumeric())
            .collect()
    };

    let settings = InterpolantSettings::builder(RBFKernelType::Cubic)
        .fitting_accuracy(FittingAccuracy {
            tolerance: TOLERANCE,
            tolerance_type: FittingAccuracyType::Relative,
        })
        .build();
    let points = generate_random_points(3000, 3, Some(1));
    let (values, _) = field(&points, 1e4);
    let rms = values.norm_l2() / (values.nrows() as f64).sqrt();
    // A threshold of 0 forces the FMM evaluator, and the largest one the direct evaluator.
    let mut fitted = RBFInterpolator::builder(points, values, settings)
        .params(
            Params::builder(RBFKernelType::Cubic)
                .direct_eval_threshold(0)
                .build(),
        )
        .build();

    let path = std::env::temp_dir().join(format!(
        "ferreus_rbf_missing_order_{}.json",
        std::process::id()
    ));
    fitted.save_model(&path).unwrap();
    let saved = std::fs::read_to_string(&path).unwrap();
    let previous = saved
        .replacen("\"version\": 3", "\"version\": 2", 1)
        .replacen(
            &format!("{ORDER_KEY}{}", order(&saved)),
            &format!("{ORDER_KEY}null"),
            1,
        );
    assert!(previous.contains("\"version\": 2"));
    assert_eq!(order(&previous), "null");
    std::fs::write(&path, previous).unwrap();

    let loaded = RBFInterpolator::load_model(&path, None).unwrap();
    loaded.save_model(&path).unwrap();
    let saved_again = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_ne!(order(&saved_again), "null", "the order was not saved");

    let targets = generate_random_points(200, 3, Some(3));
    fitted.params.direct_eval_threshold = usize::MAX;
    let direct = fitted.evaluate(targets.as_ref());
    let error = (loaded.evaluate(targets.as_ref()) - &direct).norm_max() / rms;
    assert!(error < TOLERANCE, "error {error:e}");
}

#[test]
fn load_model_rejects_another_format() {
    let points = generate_random_points(20, 3, Some(1));
    let (values, _) = field(&points, 1.0);
    let settings = InterpolantSettings::builder(RBFKernelType::Linear).build();
    let rbfi = RBFInterpolator::builder(points, values, settings).build();

    let path = std::env::temp_dir().join(format!(
        "ferreus_rbf_another_format_{}.json",
        std::process::id()
    ));
    rbfi.save_model(&path).unwrap();
    let saved = std::fs::read_to_string(&path).unwrap();
    let changed = saved.replacen("\"ferreus_rbf.json\"", "\"another.json\"", 1);
    assert_ne!(saved, changed, "the format was not found");
    std::fs::write(&path, changed).unwrap();
    let loaded = RBFInterpolator::load_model(&path, None);
    let _ = std::fs::remove_file(&path);

    assert!(matches!(
        loaded,
        Err(ModelIOError::FormatMismatch { found, .. }) if found == "another.json"
    ));
}

/// A smooth field, scaled by `scale`: its values and its gradients at `points`.
fn field(points: &Mat<f64>, scale: f64) -> (Mat<f64>, Mat<f64>) {
    let n = points.nrows();
    (
        Mat::from_fn(n, 1, |i, _| {
            scale * ((3.0 * points[(i, 0)]).sin() + points[(i, 1)] + points[(i, 2)].powi(2))
        }),
        Mat::from_fn(n, 3, |i, axis| {
            scale
                * match axis {
                    0 => 3.0 * (3.0 * points[(i, 0)]).cos(),
                    1 => 1.0,
                    _ => 2.0 * points[(i, 2)],
                }
        }),
    )
}

/// Fits a field with a relative tolerance, rebuilds the interpolant from its coefficients,
/// and compares its FMM evaluator with direct evaluation of the same coefficients.
///
/// The error must be within the tolerance at any `scale`, also for the absolute tolerance that
/// the relative one amounts to. The weights grow with the data, which the rebuilt interpolant
/// does not have.
fn check_from_coefficients(
    settings: InterpolantSettings,
    scale: f64,
    num_points: usize,
    num_gradient_points: usize,
) {
    const TOLERANCE: f64 = 1e-6;
    let with_tolerance =
        |tolerance: f64, tolerance_type: FittingAccuracyType| InterpolantSettings {
            fitting_accuracy: FittingAccuracy {
                tolerance,
                tolerance_type,
            },
            ..settings
        };
    let relative = with_tolerance(TOLERANCE, FittingAccuracyType::Relative);
    let points = generate_random_points(num_points, 3, Some(1));
    let (values, _) = field(&points, scale);
    let mut num_values = num_points;
    let mut sum_of_squares = values.norm_l2().powi(2);

    let mut builder = RBFInterpolator::builder(points, values, relative);
    if num_gradient_points > 0 {
        let gradient_points = generate_random_points(num_gradient_points, 3, Some(2));
        let (_, gradients) = field(&gradient_points, scale);
        num_values += 3 * num_gradient_points;
        sum_of_squares += gradients.norm_l2().powi(2);
        builder = builder.gradient_points(gradient_points, gradients);
    }
    let fitted = builder.build();
    let rms = (sum_of_squares / num_values as f64).sqrt();
    let absolute = with_tolerance(TOLERANCE * rms, FittingAccuracyType::Absolute);

    // A threshold of 0 forces the FMM evaluator, and the largest one the direct evaluator.
    let rebuild = |settings: InterpolantSettings, direct_eval_threshold: usize| {
        RBFInterpolator::from_coefficients(
            (*fitted.points).clone(),
            Coefficients {
                point_coefficients: fitted.coefficients.point_coefficients.clone(),
                poly_coefficients: fitted.coefficients.poly_coefficients.clone(),
                gradient_coefficients: fitted.coefficients.gradient_coefficients.clone(),
            },
            fitted.gradient_points.clone(),
            settings,
            Some(
                Params::builder(settings.kernel_type)
                    .direct_eval_threshold(direct_eval_threshold)
                    .build(),
            ),
            None,
        )
    };

    let targets = generate_random_points(200, 3, Some(3));
    let direct = rebuild(relative, usize::MAX).evaluate(targets.as_ref());
    let error = |settings: InterpolantSettings| {
        let fmm = rebuild(settings, 0).evaluate(targets.as_ref());
        (&fmm - &direct).norm_max() / rms
    };

    for settings in [relative, absolute] {
        let error = error(settings);
        println!(
            "{:?} scale {scale:e}: error {error:e}",
            settings.kernel_type
        );
        assert!(
            error < TOLERANCE,
            "{:?}, {:?} tolerance, scale {scale:e}: error {error:e}",
            settings.kernel_type,
            settings.fitting_accuracy.tolerance_type,
        );
    }
}

#[test]
fn from_coefficients_is_accurate_at_any_scale() {
    for scale in [1e-3, 1.0, 1e4] {
        let linear = InterpolantSettings::builder(RBFKernelType::Linear).build();
        check_from_coefficients(linear, scale, 3000, 0);

        let spheroidal = InterpolantSettings::builder(RBFKernelType::Spheroidal)
            .drift(Drift::Constant)
            .nugget(0.2)
            .build();
        check_from_coefficients(spheroidal, scale, 3000, 0);
    }
}

#[test]
fn from_coefficients_with_gradient_points_is_accurate_at_any_scale() {
    let cubic = InterpolantSettings::builder(RBFKernelType::Cubic).build();
    for scale in [1e-3, 1.0, 1e4] {
        check_from_coefficients(cubic, scale, 1500, 1500);
    }
}
