/////////////////////////////////////////////////////////////////////////////////////////////
//
// Tests that scaling the M2L operators of a homogeneous kernel between tree levels matches
// computing the operators for every level.
//
// Created on: 10 Dec 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Verifies that scaling the M2L operators of a homogeneous kernel between tree levels
//! gives the same far field as computing the operators for every level.

use faer::{Mat, RowRef};
use ferreus_bbfmm::{FmmParams, FmmTree, Homogeneity, KernelFunction, M2LCompressionType};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::Arc;

fn distance(target: RowRef<f64>, source: RowRef<f64>) -> f64 {
    target
        .iter()
        .zip(source.iter())
        .map(|(t, s)| (t - s) * (t - s))
        .sum::<f64>()
        .sqrt()
}

/// `r`, `r³` or `r² ln r`, optionally declaring its homogeneity.
#[derive(Clone, Copy)]
struct Polyharmonic {
    degree: i32,
    declare_homogeneity: bool,
}

impl KernelFunction for Polyharmonic {
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r = distance(target, source);
        match self.degree {
            2 if r == 0.0 => 0.0,
            2 => r * r * r.ln(),
            degree => r.powi(degree),
        }
    }

    fn homogeneity(&self) -> Option<Homogeneity> {
        match (self.declare_homogeneity, self.degree) {
            (false, _) => None,
            (true, 2) => Some(Homogeneity::LogHomogeneous { degree: 2 }),
            (true, degree) => Some(Homogeneity::Homogeneous { degree }),
        }
    }
}

fn evaluate(
    kernel: Polyharmonic,
    points: &Arc<Mat<f64>>,
    weights: &Mat<f64>,
    compression: M2LCompressionType,
) -> Mat<f64> {
    let params = FmmParams {
        max_points_per_cell: 32,
        compression_type: compression,
        eval_chunk_size: 1024,
        interpolation_order: None,
    };
    let mut tree = FmmTree::new(points.clone(), 1e-6, kernel, true, None, Some(params));
    tree.set_weights(weights.as_ref(), None).unwrap();
    tree.evaluate(weights.as_ref(), None, points.as_ref().as_ref())
        .unwrap()
}

fn check(degree: i32, compression: M2LCompressionType) {
    let mut rng = StdRng::seed_from_u64(7);
    let n = 3000;
    // Distances on both sides of 1, so ln r changes sign across the tree levels.
    let points = Arc::new(Mat::from_fn(n, 3, |_, _| rng.random_range(-2.0..2.0)));
    let weights = Mat::from_fn(n, 1, |_, _| rng.random_range(-1.0..1.0));

    let scaled = evaluate(
        Polyharmonic {
            degree,
            declare_homogeneity: true,
        },
        &points,
        &weights,
        compression,
    );
    let per_level = evaluate(
        Polyharmonic {
            degree,
            declare_homogeneity: false,
        },
        &points,
        &weights,
        compression,
    );

    let kernel = Polyharmonic {
        degree,
        declare_homogeneity: false,
    };
    let direct = Mat::from_fn(n, 1, |i, _| {
        (0..n)
            .map(|j| weights[(j, 0)] * kernel.evaluate(points.row(i), points.row(j)))
            .sum::<f64>()
    });

    let scale = direct.norm_max();
    let error = |a: &Mat<f64>| (a - &direct).norm_max() / scale;
    let (scaled_error, per_level_error) = (error(&scaled), error(&per_level));

    assert!(
        scaled_error <= 2.0 * per_level_error + 1e-12,
        "degree {degree} {compression:?}: scaled operators error {scaled_error:.3e}, per-level {per_level_error:.3e}"
    );
    assert!(
        scaled_error < 1e-6,
        "degree {degree} {compression:?}: error {scaled_error:.3e}"
    );
}

#[test]
fn linear_matches_per_level_operators() {
    check(1, M2LCompressionType::ACA);
}

#[test]
fn cubic_matches_per_level_operators() {
    check(3, M2LCompressionType::ACA);
}

#[test]
fn thin_plate_matches_per_level_operators() {
    check(2, M2LCompressionType::ACA);
}

#[test]
fn thin_plate_matches_per_level_operators_svd() {
    check(2, M2LCompressionType::SVD);
}

#[test]
fn thin_plate_matches_per_level_operators_uncompressed() {
    check(2, M2LCompressionType::None);
}
