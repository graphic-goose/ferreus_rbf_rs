/////////////////////////////////////////////////////////////////////////////////////////////
//
// Implements flexible GMRES and related iterative solvers for large RBF linear systems.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use crate::{
    interpolant_config::{FittingAccuracy, FittingAccuracyType},
    progress::{ProgressMsg, ProgressSink, progress_from_rel},
};
use faer::{ColMut, ColRef, mat::AsMatRef, reborrow::ReborrowMut, unzip, zip};
use faer::{Mat, MatRef};
use std::sync::Arc;

/// Number of iterations over which the rate of convergence is measured to detect a stall.
const STALL_WINDOW: usize = 10;

/// Iterations before a stall is looked for, as the residual often falls slowly at first.
const STALL_MIN_ITERATIONS: usize = 20;

/// The solve is taken to have stalled when, at its present rate of convergence, reaching
/// the tolerance would take more than this many times the maximum number of iterations.
const STALL_ITERATION_FACTOR: f64 = 10.0;

/// Flexible GMRES implementation using Saad's algorithm structure.
///
/// This function solves `Ax = b` using FGMRES without restarts, with optional right
/// preconditioner `M`. The Krylov basis grows by a vector each iteration, so the residual
/// never rises and nothing that has been learnt about the system is thrown away, at the
/// cost of two vectors of storage per iteration.
///
/// The residual vector is kept up to date from the Givens rotations, at the cost of one
/// vector update per iteration and without a matrix-vector product, so that the stopping
/// criterion is tested exactly every iteration: the largest residual for an absolute
/// tolerance, and the 2-norm of the residual relative to that of the initial residual for a
/// relative one.
///
/// The solve stops early, reporting it through `callback`, if it has stalled: if at the rate
/// of convergence over the last [`STALL_WINDOW`] iterations the tolerance is far out of
/// reach.
///
/// # Parameters
/// - `a`: Operator function A(x)
/// - `b`: Right-hand side vector
/// - `m`: Optional right preconditioner function M(x)
/// - `x0`: Optional initial guess
/// - `first_direction`: Optional `(z, A z)` for the first Krylov direction, used in place of
///   the first preconditioner application and matrix-vector product. `z` is meant to be the
///   preconditioner applied to the initial residual (then the iterates are unchanged), but
///   FGMRES accepts any direction. Both are scaled by the initial residual norm here.
/// - `max_iterations`: Maximum number of iterations
/// - `tolerance`: Stopping criterion
/// - `callback`: Optional sink for the residual of each iteration
///
/// # Returns
/// - `x`: Approximate solution
pub fn fgmres<A, M>(
    a: &A,
    b: MatRef<f64>,
    m: Option<&M>,
    x0: Option<&Mat<f64>>,
    first_direction: Option<(MatRef<f64>, MatRef<f64>)>,
    max_iterations: usize,
    tolerance: &FittingAccuracy,
    callback: Option<Arc<dyn ProgressSink>>,
) -> Mat<f64>
where
    A: Fn(MatRef<f64>) -> Mat<f64>,
    M: Fn(MatRef<f64>) -> Mat<f64>,
{
    let n = b.nrows();
    let (mut x, mut r) = match x0.is_some() {
        true => {
            let x = x0.cloned().unwrap();
            let r = b - &a(x.as_ref());
            (x, r)
        }
        false => {
            let x = Mat::zeros(n, 1);
            let r = b.clone().to_owned();
            (x, r)
        }
    };
    let beta = match tolerance.tolerance_type {
        FittingAccuracyType::Absolute => r.col(0).norm_max(),
        FittingAccuracyType::Relative => r.col(0).norm_l2(),
    };

    if beta < f64::EPSILON {
        return x;
    }

    let r_norm = r.norm_l2();

    // The basis vectors and the preconditioned directions are kept as separate columns, so
    // that adding one never copies those already there.
    let mut v: Vec<Mat<f64>> = Vec::with_capacity(max_iterations.min(32) + 1);
    let mut z: Vec<Mat<f64>> = Vec::with_capacity(max_iterations.min(32));

    // Column `j` of the upper triangular factor of the Hessenberg matrix has `j + 1` entries.
    let mut h: Vec<Vec<f64>> = Vec::new();
    let mut g: Vec<f64> = vec![r_norm];
    let mut cs: Vec<f64> = Vec::new();
    let mut sn: Vec<f64> = Vec::new();

    // The 2-norm of the residual after each iteration, for measuring the rate of convergence.
    let mut residual_norms: Vec<f64> = vec![r_norm];

    v.push(&r / r_norm);

    for j in 0..max_iterations {
        let (zj, mut wj) = match (j, first_direction) {
            (0, Some((z0, az0))) => (z0.to_owned() / r_norm, az0.to_owned() / r_norm),
            _ => {
                // Apply preconditioner
                let w = match m {
                    Some(mfun) => mfun(v[j].as_ref()),
                    None => v[j].clone(),
                };

                // Apply matvec operator
                let aw = a(w.as_ref());
                (w, aw)
            }
        };
        z.push(zj);

        // Modified Gram-Schmidt orthogonalization
        let mut hj = vec![0.0; j + 2];
        for i in 0..=j {
            let hij = dot(v[i].col(0), wj.col(0));
            hj[i] = hij;
            axpy(&mut wj.col_mut(0), -hij, v[i].col(0));
        }

        let norm = wj.norm_l2();
        hj[j + 1] = norm;

        // Apply previous Givens rotations
        for i in 0..j {
            let temp = cs[i] * hj[i] + sn[i] * hj[i + 1];
            hj[i + 1] = -sn[i] * hj[i] + cs[i] * hj[i + 1];
            hj[i] = temp;
        }

        // Compute and apply new Givens rotation
        let (c, s, _r) = givens_rotation(hj[j], hj[j + 1]);

        hj[j] = c * hj[j] + s * hj[j + 1];
        hj.truncate(j + 1);

        let g_next = -s * g[j];
        g[j] = c * g[j];
        g.push(g_next);

        let v_next = if norm != 0.0 {
            wj / norm
        } else {
            Mat::zeros(n, 1)
        };

        // The residual is the last basis vector rotated back through the Givens rotations,
        // which reduces to this update of the residual of the previous iteration.
        for (ri, vi) in r.col_mut(0).iter_mut().zip(v_next.col(0).iter()) {
            *ri = s * s * *ri + c * g_next * *vi;
        }

        v.push(v_next);
        h.push(hj);
        cs.push(c);
        sn.push(s);
        residual_norms.push(g_next.abs());

        let iteration = j + 1;

        let res_norm = match tolerance.tolerance_type {
            FittingAccuracyType::Absolute => r.norm_max(),
            FittingAccuracyType::Relative => g_next.abs() / beta,
        };

        if let Some(sink) = &callback {
            sink.emit(ProgressMsg::SolverIteration {
                iter: iteration,
                residual: res_norm,
                progress: progress_from_rel(res_norm, beta, tolerance.tolerance),
            });
        }

        // A zero norm is a breakdown, at which the solution is exact in the space built.
        if !res_norm.is_finite() || res_norm < tolerance.tolerance || norm == 0.0 {
            x += get_solution(&h, &g, &z, iteration);
            return x;
        }

        let stalled = iteration >= STALL_MIN_ITERATIONS && {
            let rate = (residual_norms[iteration] / residual_norms[iteration - STALL_WINDOW])
                .powf(1.0 / STALL_WINDOW as f64);
            let iterations_needed = match rate < 1.0 {
                true => (tolerance.tolerance / res_norm).ln() / rate.ln(),
                false => f64::INFINITY,
            };
            iterations_needed > STALL_ITERATION_FACTOR * max_iterations as f64
        };

        if stalled || iteration == max_iterations {
            if let Some(sink) = &callback {
                sink.emit(ProgressMsg::Message {
                    message: format!(
                        "Solver stopped without converging after {} iterations, {}: residual {:.3e}, tolerance {:.3e}",
                        iteration,
                        if stalled { "having stalled" } else { "the most allowed" },
                        res_norm,
                        tolerance.tolerance,
                    ),
                });
            }
            x += get_solution(&h, &g, &z, iteration);
            return x;
        }
    }

    x
}

/// Returns the dot product of two column vectors.
fn dot(a: ColRef<f64>, b: ColRef<f64>) -> f64 {
    a.transpose() * b
}

#[allow(non_snake_case)]
/// Adds `alpha * x` to the column vector `y`.
fn axpy(Y: &mut ColMut<f64>, alpha: f64, X: ColRef<f64>) {
    zip!(&mut Y.rb_mut(), X).for_each(|unzip!(y, x)| *y += alpha * x)
}

/// Returns the update to the solution after `i` iterations: the combination of the
/// preconditioned directions `z` that minimises the residual.
fn get_solution(h: &[Vec<f64>], g: &[f64], z: &[Mat<f64>], i: usize) -> Mat<f64> {
    // Back substitution with the upper triangular factor, held by columns.
    let mut y = g[..i].to_vec();
    for col in (0..i).rev() {
        y[col] /= h[col][col];
        for row in 0..col {
            y[row] -= h[col][row] * y[col];
        }
    }

    let mut update = Mat::<f64>::zeros(z[0].nrows(), 1);
    for (zi, yi) in z.iter().zip(y.iter()) {
        axpy(&mut update.col_mut(0), *yi, zi.col(0));
    }
    update
}

/// Compute a Givens rotation: given scalars `f` and `g`,
/// returns (c, s, r) such that
///
///   [  c   s ] [ f ] = [ r ]
///   [ –s   c ] [ g ]   [ 0 ]
///
/// A port of LAPACK's dlartg.
pub fn givens_rotation(f: f64, g: f64) -> (f64, f64, f64) {
    // Safe minimum/maximum
    let safmin = f64::MIN_POSITIVE;
    let safmax = f64::MAX;

    // thresholds
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / 2.0).sqrt();

    // Trivial g=0  ->  no rotation
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    // Trivial f=0  ->  pure sine rotation
    if f == 0.0 {
        let s = g.signum();
        return (0.0, s, g.abs());
    }

    let f1 = f.abs();
    let g1 = g.abs();

    // No scaling needed
    if (rtmin..rtmax).contains(&f1) && (rtmin..rtmax).contains(&g1) {
        // r = sqrt(f^2+g^2) with sign of f
        let r = (f * f + g * g).sqrt().copysign(f);
        let c = f1 / r.abs();
        let s = g / r;
        (c, s, r)
    } else {
        // Scale to avoid under/overflow
        let u = f1.max(g1).clamp(safmin, safmax);
        let fs = f / u;
        let gs = g / u;
        let mag = (fs * fs + gs * gs).sqrt();
        let r = mag.copysign(f) * u;
        let c = fs.abs() / mag;
        let s = gs / mag;
        (c, s, r)
    }
}

pub fn schwarz_ddm_solver<A, M>(
    matvec: &A,
    rhs: MatRef<f64>,
    mut m: Option<&M>,
    max_interations: usize,
    tolerance: &FittingAccuracy,
    callback: Option<Arc<dyn ProgressSink>>,
) -> Mat<f64>
where
    A: Fn(MatRef<f64>) -> Mat<f64>,
    M: Fn(MatRef<f64>) -> Mat<f64>,
{
    let mut rg = rhs.clone().to_owned();

    let mut sg = Mat::<f64>::zeros(rhs.nrows(), rhs.ncols());

    let beta = match tolerance.tolerance_type {
        FittingAccuracyType::Absolute => rg.col(0).norm_max(),
        FittingAccuracyType::Relative => rg.col(0).norm_l2(),
    };

    let mut res_norm = beta.clone();

    let mut iteration = 0usize;

    if let Some(precon) = m.as_mut() {
        while res_norm > tolerance.tolerance && iteration < max_interations {
            sg += precon(rg.col(0).as_mat_ref().as_col_shape(1));
            rg = rhs - matvec(sg.as_ref());
            res_norm = match tolerance.tolerance_type {
                FittingAccuracyType::Absolute => rg.norm_max(),
                FittingAccuracyType::Relative => rg.norm_l2() / beta,
            };

            iteration += 1;

            if let Some(sink) = &callback {
                sink.emit(ProgressMsg::SolverIteration {
                    iter: iteration,
                    residual: res_norm,
                    progress: progress_from_rel(res_norm, beta, tolerance.tolerance),
                });
            }
        }
    }

    sg
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Collects what the solver reports.
    #[derive(Default, Debug)]
    struct Recorder {
        residuals: Mutex<Vec<f64>>,
        messages: Mutex<Vec<String>>,
    }

    impl ProgressSink for Recorder {
        fn emit(&self, msg: ProgressMsg) {
            match msg {
                ProgressMsg::SolverIteration { residual, .. } => {
                    self.residuals.lock().unwrap().push(residual)
                }
                ProgressMsg::Message { message } => self.messages.lock().unwrap().push(message),
                _ => {}
            }
        }
    }

    fn test_system(n: usize) -> (Mat<f64>, Mat<f64>) {
        let a_mat = Mat::from_fn(n, n, |i, j| {
            if i == j {
                4.0 + i as f64 * 0.1
            } else {
                1.0 / (1.0 + (i as f64 - j as f64).abs())
            }
        });
        let b = Mat::from_fn(n, 1, |i, _| (i as f64 * 0.7).sin());
        (a_mat, b)
    }

    /// The residual reported each iteration, which is kept up to date from the Givens
    /// rotations, is the residual of the solution that stopping there returns, in the norm
    /// of the tolerance: the largest residual for an absolute tolerance, and the 2-norm
    /// relative to that of the right-hand side for a relative one.
    #[test]
    fn reported_residual_is_the_true_residual() {
        let n = 60;
        let (a_mat, b) = test_system(n);
        let a = |x: MatRef<f64>| &a_mat * x;
        let m = |r: MatRef<f64>| Mat::from_fn(n, 1, |i, _| r[(i, 0)] / a_mat[(i, i)]);

        for tolerance_type in [FittingAccuracyType::Absolute, FittingAccuracyType::Relative] {
            // A tolerance that is never met, so each solve runs for all of its iterations.
            let tolerance = FittingAccuracy {
                tolerance: 1e-300,
                tolerance_type,
            };
            for iterations in 1..=12 {
                let recorder = Arc::new(Recorder::default());
                let x = fgmres(
                    &a,
                    b.as_ref(),
                    Some(&m),
                    None,
                    None,
                    iterations,
                    &tolerance,
                    Some(recorder.clone()),
                );
                let reported = *recorder.residuals.lock().unwrap().last().unwrap();
                let residual = &b - &a_mat * &x;
                let actual = match tolerance_type {
                    FittingAccuracyType::Absolute => residual.norm_max(),
                    FittingAccuracyType::Relative => residual.norm_l2() / b.norm_l2(),
                };
                assert!(
                    (reported - actual).abs() <= 1e-12,
                    "iteration {iterations}: reported {reported:e}, actual {actual:e}"
                );
            }
        }
    }

    /// An absolute tolerance stops the solve at the first iteration whose largest residual
    /// is within it.
    #[test]
    fn absolute_tolerance_stops_at_the_first_iteration_within_it() {
        let n = 60;
        let (a_mat, b) = test_system(n);
        let a = |x: MatRef<f64>| &a_mat * x;
        let tolerance = FittingAccuracy {
            tolerance: 1e-6,
            tolerance_type: FittingAccuracyType::Absolute,
        };

        let recorder = Arc::new(Recorder::default());
        let no_precon: Option<&fn(MatRef<f64>) -> Mat<f64>> = None;
        let x = fgmres(
            &a,
            b.as_ref(),
            no_precon,
            None,
            None,
            100,
            &tolerance,
            Some(recorder.clone()),
        );

        let residuals = recorder.residuals.lock().unwrap();
        assert!((&b - &a_mat * &x).norm_max() < tolerance.tolerance);
        assert!(*residuals.last().unwrap() < tolerance.tolerance);
        assert!(
            residuals[..residuals.len() - 1]
                .iter()
                .all(|r| *r >= tolerance.tolerance)
        );
        assert!(recorder.messages.lock().unwrap().is_empty());
    }

    /// A solve that cannot converge stops once it has stalled, well before the most
    /// iterations allowed, and says so.
    #[test]
    fn stalled_solve_stops_early() {
        // A singular operator, with a right-hand side that is mostly outside its range.
        let n = 200;
        let a = |x: MatRef<f64>| {
            Mat::from_fn(n, 1, |i, _| {
                if i < n / 2 {
                    (1.0 + i as f64) * x[(i, 0)]
                } else {
                    0.0
                }
            })
        };
        let b = Mat::from_fn(n, 1, |_, _| 1.0);
        let tolerance = FittingAccuracy {
            tolerance: 1e-8,
            tolerance_type: FittingAccuracyType::Relative,
        };

        let recorder = Arc::new(Recorder::default());
        let no_precon: Option<&fn(MatRef<f64>) -> Mat<f64>> = None;
        fgmres(
            &a,
            b.as_ref(),
            no_precon,
            None,
            None,
            100,
            &tolerance,
            Some(recorder.clone()),
        );

        let iterations = recorder.residuals.lock().unwrap().len();
        let messages = recorder.messages.lock().unwrap();
        assert!(iterations < 100, "ran for {iterations} iterations");
        assert_eq!(messages.len(), 1);
        assert!(messages[0].contains("stalled"), "{}", messages[0]);
    }

    /// Seeding FGMRES with the preconditioned right-hand side and its product reproduces
    /// the iterates of a zero initial guess, while skipping those two operator applications.
    #[test]
    fn first_direction_matches_zero_start() {
        let n = 40;
        let a_mat = Mat::from_fn(n, n, |i, j| {
            if i == j {
                4.0 + i as f64 * 0.1
            } else {
                1.0 / (1.0 + (i as f64 - j as f64).abs())
            }
        });
        let b = Mat::from_fn(n, 1, |i, _| (i as f64 * 0.7).sin());
        let a = |x: MatRef<f64>| &a_mat * x;
        // A diagonal (Jacobi) preconditioner.
        let m = |r: MatRef<f64>| Mat::from_fn(n, 1, |i, _| r[(i, 0)] / a_mat[(i, i)]);
        let tolerance = FittingAccuracy {
            tolerance: 1e-10,
            tolerance_type: FittingAccuracyType::Relative,
        };

        let zero_start = fgmres(&a, b.as_ref(), Some(&m), None, None, 100, &tolerance, None);

        let z0 = m(b.as_ref());
        let az0 = a(z0.as_ref());
        let seeded = fgmres(
            &a,
            b.as_ref(),
            Some(&m),
            None,
            Some((z0.as_ref(), az0.as_ref())),
            100,
            &tolerance,
            None,
        );

        let difference = (&zero_start - &seeded).norm_max();
        assert!(difference < 1e-12, "seeded solve differs by {difference:e}");
        assert!((&a_mat * &seeded - &b).norm_l2() / b.norm_l2() < 1e-9);
    }
}
