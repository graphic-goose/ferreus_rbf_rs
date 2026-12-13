/////////////////////////////////////////////////////////////////////////////////////////////
//
// Tests sources with gradient weights: the FMM against direct sums, and direct sums against
// finite differences.
//
// Created on: 12 Dec 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Sources with gradient weights: the FMM against direct sums, and direct sums against
//! finite differences.

use faer::Mat;
use ferreus_bbfmm::FmmParams;
use ferreus_rbf_utils::{FmmTree, KernelParams, KernelType, evaluate_direct};
use std::sync::Arc;

/// Deterministic values in [0, 1).
fn uniform(nrows: usize, ncols: usize, seed: u64) -> Mat<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut values = Mat::<f64>::zeros(nrows, ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values[(i, j)] = (state >> 11) as f64 / (1u64 << 53) as f64;
        }
    }
    values
}

/// Kernels that support gradient weights.
fn kernels() -> Vec<KernelParams> {
    vec![KernelParams::builder(KernelType::CubicRbf).build()]
}

#[test]
fn direct_gradients_match_finite_differences() {
    let sources = uniform(50, 3, 1);
    let weights = uniform(50, 1, 2);
    let gradient_weights = uniform(50, 3, 3);
    let targets = uniform(20, 3, 4);
    let h = 1e-6;

    for kernel in kernels() {
        let evaluate = |targets: &Mat<f64>, with_gradients: bool| {
            evaluate_direct(
                targets.as_ref(),
                sources.as_ref(),
                weights.as_ref(),
                Some(gradient_weights.as_ref()),
                &kernel,
                with_gradients,
                64,
            )
            .unwrap()
        };
        let (_, gradients) = evaluate(&targets, true);
        let gradients = gradients.unwrap();

        for axis in 0..3 {
            let shifted = |sign: f64| {
                Mat::from_fn(20, 3, |i, j| {
                    targets[(i, j)] + if j == axis { sign * h } else { 0.0 }
                })
            };
            let (plus, _) = evaluate(&shifted(1.0), false);
            let (minus, _) = evaluate(&shifted(-1.0), false);
            for i in 0..20 {
                let difference = (plus[(i, 0)] - minus[(i, 0)]) / (2.0 * h);
                let error = (difference - gradients[(i, axis)]).abs();
                let scale = gradients[(i, axis)].abs().max(1.0);
                assert!(
                    error < 1e-5 * scale,
                    "{:?} axis {axis} row {i}: {difference} vs {}",
                    kernel.kernel_type,
                    gradients[(i, axis)]
                );
            }
        }
    }
}

#[test]
fn fmm_matches_direct_sums() {
    let num_points = 6000;
    let sources = Arc::new(uniform(num_points, 3, 5));
    let weights = uniform(num_points, 1, 6);
    let gradient_weights = uniform(num_points, 3, 7);
    // Values at one half of the sources and gradients at the other.
    let value_targets = sources.as_ref().subrows(0, num_points / 2).to_owned();
    let gradient_targets = sources
        .as_ref()
        .subrows(num_points / 2, num_points / 2)
        .to_owned();
    let params = FmmParams {
        max_points_per_cell: 64,
        ..FmmParams::new_defaults()
    };

    for kernel in kernels() {
        let (expected_values, _) = evaluate_direct(
            value_targets.as_ref(),
            sources.as_ref().as_ref(),
            weights.as_ref(),
            Some(gradient_weights.as_ref()),
            &kernel,
            false,
            1024,
        )
        .unwrap();
        let (_, expected_gradients) = evaluate_direct(
            gradient_targets.as_ref(),
            sources.as_ref().as_ref(),
            weights.as_ref(),
            Some(gradient_weights.as_ref()),
            &kernel,
            true,
            1024,
        )
        .unwrap();
        let expected_gradients = expected_gradients.unwrap();

        let mut tree = FmmTree::new(sources.clone(), 1e-8, kernel, true, None, Some(params));
        tree.set_weights(weights.as_ref(), Some(gradient_weights.as_ref()))
            .unwrap();
        let (values, gradients) = tree
            .evaluate_values_and_gradients(
                weights.as_ref(),
                Some(gradient_weights.as_ref()),
                value_targets.as_ref(),
                gradient_targets.as_ref(),
            )
            .unwrap();

        let value_error = (&values - &expected_values).norm_max() / expected_values.norm_max();
        let gradient_error =
            (&gradients - &expected_gradients).norm_max() / expected_gradients.norm_max();
        println!(
            "{:?}: value error {value_error:.2e}, gradient error {gradient_error:.2e}",
            kernel.kernel_type
        );
        assert!(
            value_error < 1e-6,
            "{:?}: {value_error:e}",
            kernel.kernel_type
        );
        assert!(
            gradient_error < 1e-5,
            "{:?}: {gradient_error:e}",
            kernel.kernel_type
        );

        // The same weights without gradient weights still give the plain kernel sums.
        let (expected_plain, _) = evaluate_direct(
            value_targets.as_ref(),
            sources.as_ref().as_ref(),
            weights.as_ref(),
            None,
            &kernel,
            false,
            1024,
        )
        .unwrap();
        tree.set_weights(weights.as_ref(), None).unwrap();
        let plain = tree
            .evaluate(weights.as_ref(), None, value_targets.as_ref())
            .unwrap();
        let plain_error = (&plain - &expected_plain).norm_max() / expected_plain.norm_max();
        assert!(
            plain_error < 1e-6,
            "{:?}: {plain_error:e}",
            kernel.kernel_type
        );
    }
}
