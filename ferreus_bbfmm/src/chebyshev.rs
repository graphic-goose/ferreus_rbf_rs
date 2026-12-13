/////////////////////////////////////////////////////////////////////////////////////////////
//
// Builds Chebyshev interpolation operators and compressed M2L transfer operators for BBFMM.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use crate::{
    KernelFunction, aca,
    bbfmm::{M2LCompressionType, M2LScaling, PrecomputeOperators},
    linear_tree::{BreakpointSide, breakpoint_side_of_vector},
    traits::Homogeneity,
    utils,
};
use faer::{
    Accum, ColRef, Mat, MatMut, MatRef, Par, RowRef,
    linalg::matmul::matmul,
    prelude::{Reborrow, ReborrowMut},
    row::generic::Row,
    unzip, zip,
};
use itertools::{Itertools, iproduct};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use std::collections::HashMap;

// # References
// [1] W. Fong, E. Darve, The black-box fast multipole method, Journal of Computational Physics 228 (23) (2009) 8712-8725.
// [2] M. Messner, B. Bramas, O. Coulaud, E. Darve, Optimized M2L Kernels for the Chebyshev Interpolation based Fast Multipole Method (2012).
// [3] Rajat Kaushik, Sandeep Kumar. Some Recursive relations of Chebyshev polynomials using standard Recurrence formulas. Int J Stat Appl Math 2016;1(1):43-45.

/// Generates Chebyshev nodes between -1 and 1 of T_n(x) for the given interpolation order.
pub(crate) fn generate_chebyshev_nodes(interpolation_order: &usize) -> Vec<f64> {
    (0..*interpolation_order)
        .rev()
        .map(|i| {
            let theta = std::f64::consts::PI * (i as f64 + 0.5) / *interpolation_order as f64;
            theta.cos()
        })
        .collect()
}

/// Calculates the Chebyshev polynomials of the first kind and their derivatives.
///
/// Uses the recurrence for `T_n` and the derived recurrence for `dT_n/dx`:
/// - `T_0 = 1`, `T_1 = x`, `T_{n+1} = 2x T_n - T_{n-1}`
/// - `T'_0 = 0`, `T'_1 = 1`, `T'_{n+1} = 2 T_n + 2x T'_n - T'_{n-1}`
fn evaluate_chebyshev_polynomials(
    num_columns: usize,
    num_rows: usize,
    nodes: &[f64],
    with_derivatives: bool,
) -> (Mat<f64>, Option<Mat<f64>>) {
    let mut tn_x = Mat::<f64>::ones(num_rows, num_columns);
    let mut dtn_x = if with_derivatives {
        Some(Mat::<f64>::zeros(num_rows, num_columns))
    } else {
        None
    };

    let nodes_col = ColRef::from_slice(nodes);

    if num_columns > 1 {
        tn_x.col_mut(1).copy_from(nodes_col);

        if let Some(ref mut dtn) = dtn_x {
            dtn.col_mut(1).fill(1.0);
        }
    }

    for j in 2..num_columns {
        if let Some(ref mut dtn) = dtn_x {
            let (t_left, t_right) = tn_x.as_mut().split_at_col_mut(j);
            let (dt_left, dt_right) = dtn.as_mut().split_at_col_mut(j);

            let t_prev = t_left.rb().col(j - 1);
            let t_prev2 = t_left.rb().col(j - 2);
            let dt_prev = dt_left.rb().col(j - 1);
            let dt_prev2 = dt_left.rb().col(j - 2);

            let mut t_curr = t_right.col_mut(0);
            let mut dt_curr = dt_right.col_mut(0);

            zip!(
                t_curr.rb_mut(),
                dt_curr.rb_mut(),
                nodes_col,
                t_prev,
                t_prev2,
                dt_prev,
                dt_prev2
            )
            .for_each(|unzip!(t, dt, x, t1, t2, dt1, dt2)| {
                *t = 2.0 * x * t1 - t2;
                *dt = 2.0 * t1 + 2.0 * x * dt1 - dt2;
            });
        } else {
            let (t_left, t_right) = tn_x.as_mut().split_at_col_mut(j);

            let t_prev = t_left.rb().col(j - 1);
            let t_prev2 = t_left.rb().col(j - 2);
            let mut t_curr = t_right.col_mut(0);

            zip!(t_curr.rb_mut(), nodes_col, t_prev, t_prev2).for_each(|unzip!(t, x, t1, t2)| {
                *t = 2.0 * x * t1 - t2;
            });
        }
    }

    (tn_x, dtn_x)
}

/// Applies the linear transformation to normalize Chebyshev evaluations into interpolation basis.
/// Returns S(x) matrix used for scaling/interpolating.
fn calculate_sn(
    tn_x: Mat<f64>,
    polynomial_nodes: &Mat<f64>,
    interpolation_order: usize,
) -> Mat<f64> {
    let mut sn = tn_x * &polynomial_nodes.transpose();

    sn.col_iter_mut().for_each(|col| {
        col.iter_mut().for_each(|element| {
            *element = (*element * 2.0 - 1.0) / interpolation_order as f64;
        });
    });
    sn
}

/// Returns `dS/dx` in the reference coordinate `x ∈ [-1, 1]`.
fn calculate_dsn_dx(
    dtn_x: Mat<f64>,
    polynomial_nodes: &Mat<f64>,
    interpolation_order: usize,
) -> Mat<f64> {
    let mut dsn = dtn_x * &polynomial_nodes.transpose();
    let scale = 2.0 / interpolation_order as f64;

    dsn.col_iter_mut()
        .for_each(|col| col.iter_mut().for_each(|element| *element *= scale));

    dsn
}

/// Calculates the one-dimensional child-to-parent M2M transfer operators.
///
/// The operators for the lower and upper child positions are stored as
/// adjacent column blocks:
///
/// ```text
/// [lower | upper]
/// ```
///
/// This allows each p × p operator to be accessed directly from the
/// column-major Faer matrix.
fn get_m2m_transfer_operators(
    interpolation_order: usize,
    cheb_nodes: &[f64],
    polynomial_nodes: &Mat<f64>,
) -> Mat<f64> {
    let num_child_nodes = 2 * interpolation_order;

    // Scale the Chebyshev nodes into the lower and upper halves of the
    // parent interval.
    let child_nodes: Vec<f64> = (0..num_child_nodes)
        .map(|i| {
            if i < interpolation_order {
                (cheb_nodes[i] - 1.0) * 0.5
            } else {
                (cheb_nodes[i - interpolation_order] + 1.0) * 0.5
            }
        })
        .collect();

    let (child_polynomials, _) =
        evaluate_chebyshev_polynomials(interpolation_order, num_child_nodes, &child_nodes, false);

    // Transposing the parent-to-child interpolation gives the
    // child-to-parent M2M operators. Calculating the transpose directly
    // stores the lower and upper operators as adjacent column blocks.
    let mut operators = Mat::<f64>::zeros(interpolation_order, num_child_nodes);

    let scale = 2.0 / interpolation_order as f64;

    matmul(
        &mut operators,
        Accum::Replace,
        polynomial_nodes,
        child_polynomials.transpose(),
        scale,
        Par::Seq,
    );

    // Apply the constant Chebyshev interpolation correction.
    let offset = 1.0 / interpolation_order as f64;

    operators.col_iter_mut().for_each(|column| {
        column.iter_mut().for_each(|value| *value -= offset);
    });

    operators
}

/// Applies the one-dimensional Chebyshev transfer operators along each
/// dimension of the coefficient tensor.
///
/// The M2M operators are stored in their child-to-parent form. Their
/// transposes are used for L2L.
///
/// Each result is stored with the next dimension contiguous, allowing the
/// same matrix multiplication to be repeated for any number of dimensions.
/// After the final multiplication the coefficients are back in their
/// original order.
///
/// The result is returned in `scratch[0]`.
pub(crate) fn apply_cheb_tensor_transfer(
    input: &[f64],
    scratch: &mut [Mat<f64>; 2],
    transfer_operators: MatRef<'_, f64>,
    child_index: usize,
    interpolation_order: usize,
    dimensions: usize,
    transpose: bool,
) {
    assert!(dimensions > 0);

    let num_nodes = interpolation_order.pow(dimensions as u32);

    assert_eq!(input.len(), num_nodes);
    assert_eq!(scratch[0].nrows(), num_nodes);
    assert_eq!(scratch[1].nrows(), num_nodes);

    // Copy the input coefficients into the first workspace.
    scratch[0].col_as_slice_mut(0).copy_from_slice(input);

    // Start with the fastest-changing dimension. Storing each result in
    // transposed form makes the next dimension contiguous.
    for axis in (0..dimensions).rev() {
        let child_side = (child_index >> axis) & 1;

        let operator = transfer_operators
            .rb()
            .subcols(child_side * interpolation_order, interpolation_order);

        {
            let (current, next) = scratch.split_at_mut(1);

            // View the coefficients as a matrix with the current dimension
            // along its rows.
            let current = MatRef::from_column_major_slice(
                current[0].col_as_slice(0),
                interpolation_order,
                num_nodes / interpolation_order,
            );

            // Store the result transposed so that the next dimension becomes
            // contiguous in memory.
            let next = MatMut::from_column_major_slice_mut(
                next[0].col_as_slice_mut(0),
                num_nodes / interpolation_order,
                interpolation_order,
            );

            if transpose {
                // Apply the transposed operator for L2L.
                matmul(
                    next,
                    Accum::Replace,
                    current.transpose(),
                    operator,
                    1.0,
                    Par::Seq,
                );
            } else {
                // Apply the child-to-parent operator for M2M.
                matmul(
                    next,
                    Accum::Replace,
                    current.transpose(),
                    operator.transpose(),
                    1.0,
                    Par::Seq,
                );
            }
        }

        // Use this result as the input to the next dimension.
        scratch.swap(0, 1);
    }
}

/// Generates all possible M2L vectors in [-3,3]^d and a set of unique reference vectors from which
/// all other interactions can be realised by way of symmetry permutations.
/// Reference vectors are defined in [2] for the 3D case, as:
///  t1, t2, t3 >= 0 &
///  t1 >= t2 >= t3 >= 0
///
///  For 2D and 3D this equates to:
///      2D                        3D
///    [2, 0]                  [2, 0, 0]
///    [2, 1]                  [2, 1, 0]
///    [2, 2]                  [2, 2, 0]
///    [3, 0]                  [3, 0, 0]
///    [3, 1]                  [3, 1, 0]
///    [3, 2]                  [3, 2, 0]
///    [3, 3]                  [3, 3, 0]
///                            [2, 1, 1]
///                            [2, 2, 1]
///                            [3, 1, 1]
///                            [3, 2, 1]
///                            [3, 3, 1]
///                            [2, 2, 2]
///                            [3, 2, 2]
///                            [3, 3, 2]
///                            [3, 3, 3]
fn get_m2l_vectors(dimensions: &usize) -> (Mat<i32>, Mat<i32>) {
    let vector_range: Vec<i32> = (-3..4).into_iter().collect();
    let all_m2l_vectors = utils::cartesian_product::<i32>(&vector_range, *dimensions);
    let mut reference_m2l_vectors: Vec<i32> = Vec::new();

    let base_vector_range: Vec<i32> = (0..4).into_iter().collect();
    let base_vectors = utils::cartesian_product::<i32>(&base_vector_range, *dimensions);

    base_vectors.row_iter().for_each(|row| {
        if row[0] >= 2 {
            let mut valid = true;
            for i in 1..*dimensions {
                if row[i] > row[i - 1] {
                    valid = false;
                    break;
                }
            }
            if valid {
                reference_m2l_vectors.extend(row.iter());
            }
        }
    });

    let num_rows = reference_m2l_vectors.len() / dimensions;

    let reference_m2l_vectors = Mat::from_fn(num_rows, *dimensions, |i, j| {
        reference_m2l_vectors[i * *dimensions + j]
    });

    (all_m2l_vectors, reference_m2l_vectors)
}

/// Maps from multi-index to rows and columns of K matrix, as per section 3.1 of [2].
fn map_multi_index_to_k(alpha: &Vec<usize>, interpolation_order: &usize) -> usize {
    let alpha_length = alpha.len();
    let m_alpha: usize;

    if alpha_length == 1 {
        m_alpha = alpha[0] - 1;
    } else if alpha_length == 2 {
        m_alpha = (alpha[0] - 1) * interpolation_order + (alpha[1] - 1);
    } else {
        m_alpha = (alpha[0] - 1) * interpolation_order.pow(2)
            + (alpha[1] - 1) * interpolation_order
            + (alpha[2] - 1);
    }

    m_alpha
}

/// Permutes the multi-index for the axial symmetry case, as per equation 21 in [2].
fn permute_multi_index_axial(
    alpha: &RowRef<usize>,
    transfer_vector: RowRef<i32>,
    interpolation_order: &usize,
) -> Vec<usize> {
    let mut pi_a_t: Vec<usize> = Vec::new();

    alpha.iter().enumerate().for_each(|(idx, a_i)| {
        let value: usize;
        if transfer_vector[idx] < 0 {
            value = interpolation_order - (a_i - 1);
        } else {
            value = *a_i;
        }
        pi_a_t.push(value);
    });

    pi_a_t
}

/// Permutes the multi-index for the diagonal symmetry case, as per equation 22 in [2].
fn permute_multi_index_diagonal(alpha: &RowRef<usize>, sort_indices: &[usize]) -> Vec<usize> {
    // Reorder alpha based on the sorted indices
    sort_indices.iter().map(|&i| alpha[i]).collect()
}

/// Computes permutation indices that map a permuted multi-index to row and column indices in the K matrix
/// as per equations 26 and 27 from [2].
fn calculate_diagonal_axial_permutation_indices(
    transfer_vector: Option<RowRef<i32>>,
    sort_indices: Option<&[usize]>,
    interpolation_order: &usize,
    multi_indices: &Mat<usize>,
    diagonal: bool,
) -> Vec<usize> {
    let size = multi_indices.shape().0;
    let mut permutation_indices: Vec<usize> = vec![0; size];
    let mut alpha: RowRef<usize>;
    let mut alpha_prime: Vec<usize>;
    let mut i: usize;

    for j in 0..size {
        alpha = multi_indices.row(j);

        if diagonal {
            alpha_prime = permute_multi_index_diagonal(&alpha, &sort_indices.unwrap());
        } else {
            alpha_prime =
                permute_multi_index_axial(&alpha, transfer_vector.unwrap(), &interpolation_order)
        }

        i = map_multi_index_to_k(&alpha_prime, &interpolation_order);

        permutation_indices[i] = j;
    }

    permutation_indices
}

/// Finds matching rows in `all_m2l_vectors` that correspond to each
/// axis flip permutations.
fn lookup_axial_permutation_cases(
    axis_sign_permutations: &Mat<i32>,
    all_m2l_vectors: &Mat<i32>,
) -> Vec<usize> {
    let mut matching_indices: Vec<usize> = Vec::new();

    for vector in all_m2l_vectors.row_iter() {
        let flip_axes = Row::from_iter(vector.iter().map(|axis| if *axis < 0 { -1 } else { 1 }));

        for (idx, permutation) in axis_sign_permutations.row_iter().enumerate() {
            if flip_axes == permutation {
                matching_indices.push(idx);
                break;
            }
        }
    }

    matching_indices
}

/// Finds matching rows in `all_m2l_vectors` that correspond to each
/// diagonal flip permutations.
fn lookup_diagonal_permutation_cases(
    axis_order_permutations: &Vec<Vec<usize>>,
    all_m2l_vectors: &Mat<i32>,
) -> Vec<usize> {
    let m2l_vector_sorted_axes: Vec<Vec<usize>> = all_m2l_vectors
        .row_iter()
        .map(|row| {
            let abs_row_vec: Vec<i32> = row.iter().map(|axis| axis.abs() * -1).collect();
            utils::argsort(&abs_row_vec)
        })
        .collect();

    let mut matching_indices: Vec<usize> = Vec::new();

    for sort_axes in m2l_vector_sorted_axes.iter() {
        for (idx, permutation) in axis_order_permutations.iter().enumerate() {
            if sort_axes == permutation {
                matching_indices.push(idx);
                break;
            }
        }
    }

    matching_indices
}

/// Combines axial + diagonal permutation cases to index into precomputed reference operators.
fn lookup_combined_permutation_cases(
    combined_permutation_cases: &Vec<Vec<usize>>,
    permutation_combinations: &Vec<Vec<usize>>,
) -> Vec<usize> {
    let mut matching_indices: Vec<usize> = Vec::new();

    for case in combined_permutation_cases.iter() {
        for (idx, combination) in permutation_combinations.iter().enumerate() {
            if combination == case {
                matching_indices.push(idx);
                break;
            }
        }
    }

    matching_indices
}

/// Finds the indices of the relevant reference M2L vector for all possible M2L vectors
/// as per equations 26 and 27 in [2].
fn lookup_reference_vectors(
    all_m2l_vectors: &Mat<i32>,
    reference_m2l_vectors: &Mat<i32>,
) -> Vec<usize> {
    let mut matching_indices: Vec<usize> = vec![0; all_m2l_vectors.shape().0];

    // Sort the absolute values of each row in both arrays
    let mut sorted_reference_vectors = reference_m2l_vectors.clone();

    sorted_reference_vectors.row_iter_mut().for_each(|row| {
        let mut sorted_row_vec = Vec::from_iter(row.cloned().iter().cloned());
        sorted_row_vec.sort();
        row.iter_mut()
            .enumerate()
            .for_each(|(idx, val)| *val = sorted_row_vec[idx]);
    });

    for (global_idx, vector) in all_m2l_vectors.row_iter().enumerate() {
        let transfer_vec = {
            let mut sorted_vec: Vec<i32> = vector.iter().map(|i| i.abs()).collect();
            sorted_vec.sort();

            Row::from_iter(sorted_vec)
        };

        // Find the index of the first matching row in the reference array for each row in the transfer array
        for (idx, reference) in sorted_reference_vectors.row_iter().enumerate() {
            if transfer_vec == reference {
                matching_indices[global_idx] = idx;
                break;
            }
        }
    }

    matching_indices
}

/// Index, into the permutation tables of [`get_permutation_lookups`], of the symmetry
/// that maps a transfer vector of any length onto its reference vector: the vector's
/// absolute components in decreasing order.
pub(crate) fn permutation_case(vector: &[i32]) -> usize {
    let dimensions = vector.len();
    let signs = vector
        .iter()
        .fold(0, |bits, &component| bits << 1 | (component >= 0) as usize);
    let negated_sizes: Vec<i32> = vector.iter().map(|component| -component.abs()).collect();
    let axis_order = utils::argsort(&negated_sizes);
    let order_case = (0..dimensions)
        .permutations(dimensions)
        .position(|permutation| permutation == axis_order)
        .unwrap();
    let num_axis_orders: usize = (1..=dimensions).product();

    signs * num_axis_orders + order_case
}

/// Precomputes the full set of permutation lookup tables to use in exploiting symmetries in M2L operators.
fn get_permutation_lookups(
    dimensions: &usize,
    interpolation_order: &usize,
    all_m2l_vectors: &Mat<i32>,
    reference_m2l_vectors: &Mat<i32>,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
    let dimension_range = 0..*dimensions;
    let len_dim_range = dimension_range.len();

    let axis_order_permutations: Vec<Vec<usize>> = dimension_range
        .into_iter()
        .permutations(len_dim_range)
        .unique()
        .collect();

    let axis_sign_permutations = utils::cartesian_product::<i32>(&vec![-1, 1], *dimensions);

    let num_axis_order_permutations: usize = axis_order_permutations.len();
    let num_axis_sign_permutations = axis_sign_permutations.shape().0;

    let multi_indices_range: Vec<usize> = (1..interpolation_order + 1).collect();

    let multi_indices = utils::cartesian_product::<usize>(&multi_indices_range, *dimensions);

    let unique_diagonal_permutation_indices: Vec<Vec<usize>> = axis_order_permutations
        .iter()
        .map(|i| {
            calculate_diagonal_axial_permutation_indices(
                None,
                Some(i),
                &interpolation_order,
                &multi_indices,
                true,
            )
        })
        .collect();

    let unique_axial_permutation_indices: Vec<Vec<usize>> = axis_sign_permutations
        .row_iter()
        .map(|i| {
            calculate_diagonal_axial_permutation_indices(
                Some(i),
                None,
                &interpolation_order,
                &multi_indices,
                false,
            )
        })
        .collect();

    let permutation_combinations: Vec<Vec<usize>> = iproduct!(
        0..num_axis_sign_permutations,
        0..num_axis_order_permutations
    )
    .into_iter()
    .map(|(a, b)| vec![a, b])
    .collect();

    let combined_permutation_indices: Vec<Vec<usize>> = permutation_combinations
        .iter()
        .map(|permutation| {
            let axial_permutation = &unique_axial_permutation_indices[permutation[0]];
            let diagonal_permutation = &unique_diagonal_permutation_indices[permutation[1]];
            let combo: Vec<usize> = diagonal_permutation
                .iter()
                .map(|i| axial_permutation[*i])
                .collect();
            combo
        })
        .collect();

    let inverse_permutations: Vec<Vec<usize>> = combined_permutation_indices
        .iter()
        .map(|permutation| utils::argsort(&permutation))
        .collect();

    let axial_permutation_cases =
        lookup_axial_permutation_cases(&axis_sign_permutations, all_m2l_vectors);

    let diagonal_permutation_cases =
        lookup_diagonal_permutation_cases(&axis_order_permutations, all_m2l_vectors);

    let combined_permutation_cases: Vec<Vec<usize>> = axial_permutation_cases
        .iter()
        .zip(diagonal_permutation_cases.iter())
        .map(|(a, b)| vec![*a, *b])
        .collect();

    let permutation_lookups =
        lookup_combined_permutation_cases(&combined_permutation_cases, &permutation_combinations);

    let reference_vector_lookups = lookup_reference_vectors(all_m2l_vectors, reference_m2l_vectors);

    (
        combined_permutation_indices,
        inverse_permutations,
        permutation_lookups,
        reference_vector_lookups,
    )
}

/// Generates Chebyshev target points in a unit hypercube based on the interpolation order.
fn generate_chebyshev_target_points(
    nodes: &Vec<f64>,
    dimensions: &usize,
    length: &f64,
) -> Mat<f64> {
    let mut chebyshev_target_points = utils::cartesian_product::<f64>(&nodes, *dimensions);

    chebyshev_target_points.row_iter_mut().for_each(|row| {
        row.iter_mut().for_each(|element| *element *= 0.5 * length);
    });

    chebyshev_target_points
}

/// Generates Chebyshev source points for the observation cell in the unit
/// hypercube based on the interpolation order.
fn generate_chebyshev_source_points(
    nodes: &Vec<f64>,
    reference_m2l_vector: RowRef<i32>,
    interpolation_order: &usize,
    dimensions: &usize,
    length: &f64,
) -> Mat<f64> {
    let locations_vec: Vec<f64> = (0..*interpolation_order)
        .into_iter()
        .map(|i| i as f64)
        .collect();

    let mut chebyshev_source_points = utils::cartesian_product::<f64>(&locations_vec, *dimensions);

    chebyshev_source_points.row_iter_mut().for_each(|row| {
        row.iter_mut().enumerate().for_each(|(idx, item)| {
            let initial_val = *item;
            *item =
                (reference_m2l_vector[idx] as f64 + (nodes[initial_val as usize] * 0.5)) * length;
        });
    });

    chebyshev_source_points
}

/// Smallest interpolation order considered when choosing it from an accuracy.
const MIN_INTERPOLATION_ORDER: usize = 2;

/// Largest interpolation order considered when choosing it from an accuracy.
/// If the accuracy cannot be met by this order, it is used (best effort); the search also
/// stops earlier where raising the order stops reducing the error (see [`raise_order`]).
const MAX_INTERPOLATION_ORDER: usize = 16;

/// Chooses the interpolation order from the requested accuracy.
///
/// The order is the smallest for which the far-field approximation
/// `K(x, y) ≈ S_x K(x̄, ȳ) S_yᵀ` has a maximum error no greater than `accuracy`, for
/// every reference M2L vector and every branch of the kernel (see
/// [`KernelFunction::num_branches`]). The order is stepped up at the closest transfer
/// vector, then raised until every reference vector meets the accuracy. Either step stops
/// early where two consecutive orders each fail to halve the error (see [`raise_order`]).
///
/// A homogeneous kernel has the same relative error at every level, so it is checked at
/// the coarsest interaction level (level 2) only. Any other kernel has a length scale,
/// such as a range or a compact support, and the level where it is hardest to
/// approximate depends on how that scale compares with the cells. It is checked at
/// levels 2 to [`ORDER_SEARCH_DEEPEST_LEVEL`] and the worst level sets the order.
///
/// # Arguments
///
/// * `kernel` - Function handle for evaluating the kernel.
/// * `accuracy` - Absolute accuracy of the far-field kernel approximation.
/// * `dimensions` - Number of spatial dimensions (e.g., 1, 2, or 3).
/// * `radius` - Half-width of the root node bounding box (defines cell scale).
///
/// # Returns
///
/// The interpolation order (number of Chebyshev nodes per dimension).
pub(crate) fn interpolation_order_for_accuracy<K: KernelFunction + Sync>(
    kernel: &K,
    accuracy: f64,
    dimensions: usize,
    radius: f64,
) -> usize {
    let cell_lengths = order_search_cell_lengths(kernel, radius);
    let (_, reference_m2l_vectors) = get_m2l_vectors(&dimensions);
    let num_reference_cells = reference_m2l_vectors.nrows();
    let closest = closest_m2l_vector(&reference_m2l_vectors, dimensions);

    (0..kernel.num_branches())
        .map(|branch| {
            let error = |order: usize, i: usize| {
                cell_lengths
                    .iter()
                    .map(|&cell_length| {
                        m2l_interpolation_error(
                            kernel,
                            branch,
                            order,
                            reference_m2l_vectors.row(i),
                            dimensions,
                            cell_length,
                        )
                    })
                    .fold(0.0f64, f64::max)
            };

            let order = raise_order(MIN_INTERPOLATION_ORDER, accuracy, |order| {
                error(order, closest)
            });

            raise_order(order, accuracy, |order| {
                (0..num_reference_cells)
                    .into_par_iter()
                    .map(|i| error(order, i))
                    .reduce(|| 0.0, f64::max)
            })
        })
        .max()
        .unwrap_or(MIN_INTERPOLATION_ORDER)
}

/// Raises the order from `start`, one step at a time, while `error(order)` is above
/// `accuracy` and below [`MAX_INTERPOLATION_ORDER`].
///
/// A kernel with a kink, such as a range or a compact support, stops improving with the
/// order after a few steps. When two consecutive steps each fail to halve the error, the
/// order before them is returned (best effort).
fn raise_order(start: usize, accuracy: f64, error: impl Fn(usize) -> f64) -> usize {
    let mut order = start;
    let mut current = error(order);
    let mut stalled = false;

    while current > accuracy && order < MAX_INTERPOLATION_ORDER {
        let next = error(order + 1);
        let halved = next <= 0.5 * current;
        if !halved && stalled {
            return order - 1;
        }
        stalled = !halved;
        order += 1;
        current = next;
    }

    order
}

/// Maximum error of the far-field approximation at `order` for the closest well-separated
/// cell pair, over the kernel branches and the levels that
/// [`interpolation_order_for_accuracy`] checks.
///
/// The error at the other transfer vectors falls off with the order at a similar rate,
/// so the ratio of this value at two orders estimates how the error of a whole
/// evaluation changes between them.
pub(crate) fn interpolation_error_for_order<K: KernelFunction + Sync>(
    kernel: &K,
    order: usize,
    dimensions: usize,
    radius: f64,
) -> f64 {
    let cell_lengths = order_search_cell_lengths(kernel, radius);
    let (_, reference_m2l_vectors) = get_m2l_vectors(&dimensions);
    let closest = closest_m2l_vector(&reference_m2l_vectors, dimensions);

    (0..kernel.num_branches())
        .flat_map(|branch| cell_lengths.iter().map(move |&length| (branch, length)))
        .map(|(branch, cell_length)| {
            m2l_interpolation_error(
                kernel,
                branch,
                order,
                reference_m2l_vectors.row(closest),
                dimensions,
                cell_length,
            )
        })
        .fold(0.0f64, f64::max)
}

/// Cell lengths at which the order search checks the kernel: level 2, the coarsest level
/// with M2L interactions, and, for a kernel that is not homogeneous, the finer levels down
/// to [`ORDER_SEARCH_DEEPEST_LEVEL`].
fn order_search_cell_lengths<K: KernelFunction>(kernel: &K, radius: f64) -> Vec<f64> {
    let cell_length = radius / 2.0;
    let num_levels = match kernel.homogeneity() {
        Some(_) => 1,
        None => ORDER_SEARCH_DEEPEST_LEVEL - M2L_REFERENCE_LEVEL + 1,
    };
    (0..num_levels)
        .map(|k| cell_length / 2f64.powi(k as i32))
        .collect()
}

/// Index of the closest well-separated reference M2L vector, `(2, 0, ...)`.
fn closest_m2l_vector(reference_m2l_vectors: &Mat<i32>, dimensions: usize) -> usize {
    (0..reference_m2l_vectors.nrows())
        .find(|&i| {
            reference_m2l_vectors[(i, 0)] == 2
                && (1..dimensions).all(|d| reference_m2l_vectors[(i, d)] == 0)
        })
        .unwrap()
}

/// Maximum error of the far-field approximation of one kernel branch between a source
/// cell centred at the origin and a target cell at `reference_vector · cell_length`.
///
/// The error is measured on a grid of points in each cell, including its faces and
/// corners, where interpolation errors peak.
fn m2l_interpolation_error<K: KernelFunction + Sync>(
    kernel: &K,
    branch: usize,
    order: usize,
    reference_vector: RowRef<i32>,
    dimensions: usize,
    cell_length: f64,
) -> f64 {
    let nodes = generate_chebyshev_nodes(&order);
    let (polynomial_nodes, _) = evaluate_chebyshev_polynomials(order, order, &nodes, false);

    // The same Chebyshev node layout as the M2L operators.
    let source_nodes = generate_chebyshev_target_points(&nodes, &dimensions, &cell_length);
    let target_nodes = generate_chebyshev_source_points(
        &nodes,
        reference_vector,
        &order,
        &dimensions,
        &cell_length,
    );

    let samples_per_axis = match dimensions {
        1 => 64,
        2 => 14,
        _ => 6,
    };
    let unit_values: Vec<f64> = (0..samples_per_axis)
        .map(|i| i as f64 / (samples_per_axis - 1) as f64 - 0.5)
        .collect();
    let unit_samples = utils::cartesian_product(&unit_values, dimensions);

    let source_center = vec![0.0; dimensions];
    let target_center: Vec<f64> = (0..dimensions)
        .map(|d| reference_vector[d] as f64 * cell_length)
        .collect();

    let mut target_samples = Mat::<f64>::from_fn(unit_samples.nrows(), dimensions, |i, d| {
        target_center[d] + unit_samples[(i, d)] * cell_length
    });
    let mut source_samples = Mat::<f64>::from_fn(unit_samples.nrows(), dimensions, |i, d| {
        source_center[d] + unit_samples[(i, d)] * cell_length
    });

    let branch_matrix = |targets: MatRef<f64>, sources: MatRef<f64>| {
        Mat::<f64>::from_fn(targets.nrows(), sources.nrows(), |i, j| {
            kernel.evaluate_branch(branch, targets.row(i), sources.row(j))
        })
    };

    let exact = branch_matrix(target_samples.as_ref(), source_samples.as_ref());

    let s_target = get_approximation_coefficients(
        order,
        &mut target_samples,
        &target_center,
        &cell_length,
        &polynomial_nodes,
        &dimensions,
        false,
    )
    .values;
    let s_source = get_approximation_coefficients(
        order,
        &mut source_samples,
        &source_center,
        &cell_length,
        &polynomial_nodes,
        &dimensions,
        false,
    )
    .values;

    // K(x̄, ȳ) S_yᵀ, built in blocks of target nodes to bound memory at high orders.
    let num_nodes = target_nodes.nrows();
    let block_size = 256;
    let blocks: Vec<Mat<f64>> = (0..num_nodes.div_ceil(block_size))
        .into_par_iter()
        .map(|block| {
            let start = block * block_size;
            let rows = block_size.min(num_nodes - start);
            branch_matrix(target_nodes.subrows(start, rows), source_nodes.as_ref())
                * s_source.transpose()
        })
        .collect();

    let mut k_s_source = Mat::<f64>::zeros(num_nodes, s_source.nrows());
    for (block, values) in blocks.iter().enumerate() {
        k_s_source
            .subrows_mut(block * block_size, values.nrows())
            .copy_from(values);
    }

    let approximation = &s_target * &k_s_source;

    let mut max_error = 0.0f64;
    zip!(approximation.as_ref(), exact.as_ref())
        .for_each(|unzip!(a, e)| max_error = max_error.max((*a - *e).abs()));
    max_error
}

/// Precomputes all necessary interpolation and translation operators for the
/// Chebyshev-based Black-Box Fast Multipole Method (BBFMM).
///
/// This function is intended to be called once during initialization and reused
/// throughout the FMM evaluation. It constructs operators used in both the
/// upward (M2M) and downward (M2L, L2L) passes of the algorithm, as well as
/// precomputing permutation and reference data to enable symmetry exploitation
/// in the far-field interactions.
///
/// # Arguments
///
/// * `interpolation_order` - The number of Chebyshev nodes per axis (usually denoted `p`).
/// * `dimensions` - Number of spatial dimensions (e.g., 1, 2, or 3).
/// * `radius` - Half-width of the root node bounding box (defines cell scale).
/// * `depth` - Maximum depth of the FMM octree.
/// * `kernel_function` - Function handle for evaluating the kernel.
/// * `compression_type` - How the M2L operators are compressed, to the tolerance of
///   [`compression_tolerance`].
///
/// # Returns
///
/// PrecomputeOperators - Struct containing precomputed approximation operators.
pub fn precompute_approximation_operators<K: KernelFunction + Send + Sync>(
    interpolation_order: usize,
    dimensions: usize,
    radius: f64,
    depth: u64,
    kernel: &K,
    compression_type: &M2LCompressionType,
    breakpoint: Option<f64>,
    correction_keys: &[CorrectionKey],
) -> PrecomputeOperators {
    // let num_child_cells = (2 as usize).pow(dimensions as u32);
    let num_nodes_nd = interpolation_order.pow(dimensions as u32);

    // Generate the one dimensional Chebyshev nodes.
    let nodes = generate_chebyshev_nodes(&interpolation_order);

    // Evaluate the Chebyshev polynomials of the first kind at the nodes.
    let (polynomial_nodes, _) =
        evaluate_chebyshev_polynomials(interpolation_order, interpolation_order, &nodes, false);

    // Get the one-dimensional child-to-parent M2M transfer operators.
    let m2m_transfer_operators =
        get_m2m_transfer_operators(interpolation_order, &nodes, &polynomial_nodes);

    // Get an array of all possible M2L transfer vectors and
    // the M2L vectors for the reference domain.
    let (all_m2l_vectors, reference_m2l_vectors) = get_m2l_vectors(&dimensions);

    // Get all the permutation lookup arrays.
    let (permutation_indices, inverse_permutations, permutation_lookups, reference_vector_lookups) =
        get_permutation_lookups(
            &dimensions,
            &interpolation_order,
            &all_m2l_vectors,
            &reference_m2l_vectors,
        );

    let num_reference_cells = reference_m2l_vectors.shape().0;

    // A homogeneous kernel's operators are computed for the coarsest interaction level
    // only and scaled for the finer levels when they are applied. The extra term of a
    // log-homogeneous kernel is appended to the compressed factors, so uncompressed
    // operators of such a kernel are computed for every level instead.
    let homogeneity = match (kernel.homogeneity(), compression_type) {
        (Some(Homogeneity::LogHomogeneous { .. }), M2LCompressionType::None) => None,
        (homogeneity, _) => homogeneity,
    };
    let operator_levels: Vec<usize> = match homogeneity {
        Some(_) => (M2L_REFERENCE_LEVEL..depth as usize + 1).take(1).collect(),
        None => (M2L_REFERENCE_LEVEL..depth as usize + 1).collect(),
    };
    let log_degree = match homogeneity {
        Some(Homogeneity::LogHomogeneous { degree }) => Some(degree),
        _ => None,
    };

    // Compress the operator of every (level, reference vector) pair in parallel.
    let blocks: Vec<(
        usize,
        usize,
        (Mat<f64>, Mat<f64>),
        Option<(Mat<f64>, Mat<f64>)>,
    )> = operator_levels
        .iter()
        .flat_map(|&level| (0..num_reference_cells).map(move |i| (level, i)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(level, i)| {
            // Length of the cell at the current level.
            let cell_length_level = radius / (2usize.pow(level as u32 - 1)) as f64;

            let target_points =
                generate_chebyshev_target_points(&nodes, &dimensions, &cell_length_level);
            let source_points = generate_chebyshev_source_points(
                &nodes,
                reference_m2l_vectors.row(i),
                &interpolation_order,
                &dimensions,
                &cell_length_level,
            );

            let epsilon = compression_tolerance(interpolation_order);

            // A pair that the breakpoint of a piecewise kernel cuts uses the
            // kernel's outer formula, which is smooth; the s_lists and c_lists add
            // the correction.
            let cut = breakpoint.is_some_and(|breakpoint| {
                let vector: Vec<i32> = reference_m2l_vectors.row(i).iter().copied().collect();
                breakpoint_side_of_vector(&vector, cell_length_level, breakpoint)
                    == BreakpointSide::Cut
            });
            let operator = match cut {
                true => compress_m2l_operator(
                    &OuterFormula(kernel),
                    &source_points,
                    &target_points,
                    compression_type,
                    correction_tolerance(epsilon),
                ),
                false => compress_m2l_operator(
                    kernel,
                    &source_points,
                    &target_points,
                    compression_type,
                    epsilon,
                ),
            };

            // The r^degree operator of a log-homogeneous kernel, in factored form.
            let log_operator = log_degree.map(|degree| {
                power_operator_factors(degree, &source_points, &target_points, epsilon)
            });

            (level, i, operator, log_operator)
        })
        .collect();

    let mut truncated_u: HashMap<usize, HashMap<usize, Mat<f64>>> = HashMap::new();
    let mut truncated_vt: HashMap<usize, HashMap<usize, Mat<f64>>> = HashMap::new();
    let mut log_ranks: HashMap<usize, usize> = HashMap::new();

    for (level, i, (mut u, mut vt), log_operator) in blocks {
        // Append the factors of the log term: [U | U_log] and [Vt ; Vt_log].
        if let Some((log_u, log_vt)) = log_operator {
            let rank = u.ncols();
            let log_rank = log_u.ncols();
            u = Mat::from_fn(u.nrows(), rank + log_rank, |r, k| match k < rank {
                true => u[(r, k)],
                false => log_u[(r, k - rank)],
            });
            vt = Mat::from_fn(rank + log_rank, vt.ncols(), |k, col| match k < rank {
                true => vt[(k, col)],
                false => log_vt[(k - rank, col)],
            });
            log_ranks.insert(i, log_rank);
        }
        truncated_u.entry(level).or_default().insert(i, u);
        truncated_vt.entry(level).or_default().insert(i, vt);
    }

    let m2l_scaling = homogeneity.map(|homogeneity| M2LScaling {
        homogeneity,
        reference_level: M2L_REFERENCE_LEVEL,
        log_ranks,
    });

    // The operators of a piecewise kernel's correction, for the c_lists.
    let correction_operators = correction_keys
        .par_iter()
        .filter_map(|key| {
            compress_correction_operator(
                kernel,
                key,
                &nodes,
                dimensions,
                radius,
                compression_type,
                correction_tolerance(compression_tolerance(interpolation_order)),
            )
            .map(|operator| (*key, operator))
        })
        .collect();

    PrecomputeOperators {
        num_nodes_nd,
        polynomial_nodes,
        m2m_transfer_operators,
        u: truncated_u,
        vt: truncated_vt,
        correction_operators,
        permutation_indices,
        inverse_permutations,
        permutation_lookups,
        reference_vector_lookups,
        m2l_scaling,
    }
}

/// Relative tolerance for compressing the M2L operators at an interpolation order.
///
/// Each operator is truncated to `||K - U Vᵀ||_F <= ε ||K||_F` with `ε = 10^-order`,
/// relative to the operator's own magnitude, in line with the accuracy of the
/// interpolation. It is kept at or above `1e-14`: below that the factors only fit
/// rounding error and the compression stops truncating, which makes high orders very
/// slow to precompute.
///
/// The tolerance is deliberately not loosened for operators whose kernel values are
/// small, such as the far cells of a decaying kernel: fitted weights are often large and
/// cancel, so a small absolute error per entry can still produce a large error in the
/// result.
pub(crate) fn compression_tolerance(interpolation_order: usize) -> f64 {
    10f64.powi(-(interpolation_order as i32)).max(1e-14)
}

/// Compression tolerance of the operators of a piecewise kernel's outer formula and of
/// its correction, from the tolerance of the ordinary M2L operators.
///
/// Fitted weights cancel to many digits in sums of the kernel, but not in the sums of
/// the outer formula and of the correction taken separately, so their operators are
/// compressed more tightly than the ordinary ones.
fn correction_tolerance(epsilon: f64) -> f64 {
    (epsilon * 1e-2).max(1e-14)
}

/// The outer formula of a piecewise kernel, continued to all distances.
struct OuterFormula<'a, K>(&'a K);

impl<K: KernelFunction> KernelFunction for OuterFormula<'_, K> {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        self.0.evaluate(target, source) - self.0.evaluate_correction(target, source)
    }
}

/// The correction of a piecewise kernel.
struct Correction<'a, K>(&'a K);

impl<K: KernelFunction> KernelFunction for Correction<'_, K> {
    #[inline(always)]
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        self.0.evaluate_correction(target, source)
    }
}

/// Identifies an operator of a piecewise kernel's correction: the tree levels of the
/// target cell and of the source cell, and the reference vector of the target cell's
/// centre from the source cell's, in half sides of the smaller cell.
pub type CorrectionKey = (u64, u64, [i32; 3]);

/// The key of the correction operator between two cells, and the index of the
/// permutation that maps the pair onto the key's reference vector.
pub(crate) fn correction_key(
    target: (&[f64], f64, u64),
    source: (&[f64], f64, u64),
) -> (CorrectionKey, usize) {
    let (center, length, level) = target;
    let (source_center, source_length, source_level) = source;
    let half_side = 0.5 * length.min(source_length);
    let vector: Vec<i32> = center
        .iter()
        .zip(source_center.iter())
        .map(|(c, v)| ((c - v) / half_side).round() as i32)
        .collect();

    let mut sizes: Vec<i32> = vector.iter().map(|component| component.abs()).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let mut reference_vector = [0; 3];
    reference_vector[..sizes.len()].copy_from_slice(&sizes);

    (
        (level, source_level, reference_vector),
        permutation_case(&vector),
    )
}

/// Stride for spreading kernel samples over all point pairs: Knuth's multiplicative
/// hashing constant, about 2^32 / φ (golden ratio). Consecutive multiples, taken modulo
/// the number of pairs, are spread evenly over both point sets, whereas an even step
/// repeats the same few columns in every row. It is prime and larger than any pair
/// count (at most 16^6), so it is coprime to it and no pair is sampled twice.
const PAIR_SAMPLING_STRIDE: u64 = 2_654_435_761;

/// Root-mean-square size of the kernel between two sets of points, from a sample.
fn sampled_kernel_size<K: KernelFunction>(kernel: &K, a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let pairs = a.nrows() * b.nrows();
    let samples = pairs.min(4096);
    let sum: f64 = (0..samples)
        .map(|k| {
            // A stride that is coprime to the number of pairs visits both sets evenly.
            let pair = ((k as u64 * PAIR_SAMPLING_STRIDE) % pairs as u64) as usize;
            let value = kernel.evaluate(a.row(pair / b.nrows()), b.row(pair % b.nrows()));
            value * value
        })
        .sum();

    (sum / samples as f64).sqrt()
}

/// Compresses the operator of a piecewise kernel's correction between the Chebyshev
/// nodes of two cells that lie wholly within the breakpoint, laid out like the M2L
/// operators.
///
/// The operator is added to that of the kernel's outer formula, so it is truncated to
/// `epsilon` relative to the size of the outer formula, and `None` is returned when it
/// is negligible at that tolerance.
fn compress_correction_operator<K: KernelFunction>(
    kernel: &K,
    key: &CorrectionKey,
    nodes: &Vec<f64>,
    dimensions: usize,
    radius: f64,
    compression_type: &M2LCompressionType,
    epsilon: f64,
) -> Option<(Mat<f64>, Mat<f64>)> {
    let (level, source_level, reference_vector) = *key;
    let level_length = |level: u64| radius / (2usize.pow(level as u32 - 1)) as f64;
    let (length, source_length) = (level_length(level), level_length(source_level));
    let half_side = 0.5 * length.min(source_length);

    // As for the M2L operators, the source cell is at the origin and the target cell is
    // at the reference vector.
    let source_cell_points = generate_chebyshev_target_points(nodes, &dimensions, &source_length);
    let mut target_cell_points = generate_chebyshev_target_points(nodes, &dimensions, &length);
    target_cell_points.row_iter_mut().for_each(|row| {
        row.iter_mut()
            .enumerate()
            .for_each(|(axis, x)| *x += reference_vector[axis] as f64 * half_side);
    });

    let outer_size = sampled_kernel_size(
        &OuterFormula(kernel),
        &target_cell_points,
        &source_cell_points,
    );
    let size = sampled_kernel_size(
        &Correction(kernel),
        &target_cell_points,
        &source_cell_points,
    );
    if size <= epsilon * outer_size {
        return None;
    }

    // The operator is applied in factored form, so it is always compressed.
    let compression_type = match compression_type {
        M2LCompressionType::None => &M2LCompressionType::ACA,
        compressed => compressed,
    };

    Some(compress_m2l_operator(
        &Correction(kernel),
        &target_cell_points,
        &source_cell_points,
        compression_type,
        (epsilon * outer_size / size).min(0.1),
    ))
}

/// The finest tree level checked when choosing the order of a kernel that is not
/// homogeneous. Trees rarely go deeper, and finer cells are small next to a kernel's
/// length scale, where it is smooth.
const ORDER_SEARCH_DEEPEST_LEVEL: usize = 10;

/// The coarsest tree level with M2L interactions, at which the operators of a homogeneous
/// kernel are computed.
pub(crate) const M2L_REFERENCE_LEVEL: usize = 2;

/// Compresses the M2L operator between the Chebyshev nodes of two cells.
///
/// Returns the left and right factors, or for [`M2LCompressionType::None`] the full
/// operator and an empty right factor.
fn compress_m2l_operator<K: KernelFunction>(
    kernel: &K,
    source_points: &Mat<f64>,
    target_points: &Mat<f64>,
    compression_type: &M2LCompressionType,
    epsilon: f64,
) -> (Mat<f64>, Mat<f64>) {
    match compression_type {
        M2LCompressionType::ACA => {
            // Use Adaptive Cross Approximation (ACA) with partial pivoting
            // followed by an SVD recompression to compress the M2L operators.
            let num_rows = target_points.shape().0;
            let num_columns = source_points.shape().0;

            // Given the way the M2L operators are used in the FMM we need to parse the source and target
            // points to the generator in the opposite order to what you'd expect.
            // i.e. The target_points input for the function needs to be the Chebyshev source_points and
            // the source_points input for the function needs to be the Chebyshev target_points.
            let matrix_subset_generator =
                |rows_start: &usize,
                 rows_end: &usize,
                 columns_start: &usize,
                 columns_end: &usize| {
                    utils::get_a_matrix_subset(
                        source_points,
                        target_points,
                        kernel,
                        rows_start,
                        rows_end,
                        columns_start,
                        columns_end,
                    )
                };

            let (u, v) =
                aca::aca_partial_pivoting(num_rows, num_columns, matrix_subset_generator, &epsilon);

            aca::recompress_aca(&u, &v, &epsilon)
        }
        M2LCompressionType::SVD => {
            let a_matrix = utils::get_a_matrix(source_points, target_points, kernel);

            let svd = a_matrix.svd().unwrap();
            let ur = svd.U(); // Left singular vectors (k × k)
            let sr = svd.S(); // Singular values (vector of length k)
            let vrt = svd.V().transpose(); // Right singular vectors transposed (k × k)

            // Determine new target rank based on cumulative sum of squares
            let sigma_vec: Vec<f64> = sr.column_vector().iter().cloned().collect();
            let new_rank = aca::calculate_singular_values_cutoff(sigma_vec, &epsilon);

            // Recompress: U = Q_u * U_r * diag(sigma), V = V_r^T * Q_v^T
            let truncated_u = ur.subcols(0, new_rank).to_owned();
            let truncated_vt =
                sr.column_vector().subrows(0, new_rank).as_diagonal() * vrt.subrows(0, new_rank);

            (truncated_u, truncated_vt)
        }
        M2LCompressionType::None => {
            // Create full-size M2L reference operators.
            (
                utils::get_a_matrix(source_points, target_points, kernel),
                Mat::new(),
            )
        }
    }
}

/// Factors of the operator `|a_i - b_j|^degree` between the Chebyshev nodes `a` of the
/// source cell and `b` of the target cell, laid out like the M2L operators.
///
/// For degree 2 the factors are exact: `|a|^2 + |b|^2 - 2 a·b` has rank `d + 2`. Other
/// even degrees are compressed by SVD.
fn power_operator_factors(
    degree: i32,
    source_points: &Mat<f64>,
    target_points: &Mat<f64>,
    epsilon: f64,
) -> (Mat<f64>, Mat<f64>) {
    if degree == 2 {
        let dimensions = source_points.ncols();
        let squared_norm = |row: RowRef<f64>| row.iter().map(|x| x * x).sum::<f64>();

        let u = Mat::from_fn(source_points.nrows(), dimensions + 2, |i, k| match k {
            0 => squared_norm(source_points.row(i)),
            1 => 1.0,
            _ => source_points[(i, k - 2)],
        });
        let vt = Mat::from_fn(dimensions + 2, target_points.nrows(), |k, j| match k {
            0 => 1.0,
            1 => squared_norm(target_points.row(j)),
            _ => -2.0 * target_points[(j, k - 2)],
        });

        return (u, vt);
    }

    compress_m2l_operator(
        &PowerKernel { degree },
        source_points,
        target_points,
        &M2LCompressionType::SVD,
        epsilon,
    )
}

/// The kernel `r^degree`, used for the extra term of a log-homogeneous kernel.
struct PowerKernel {
    degree: i32,
}

impl KernelFunction for PowerKernel {
    fn evaluate(&self, target: RowRef<f64>, source: RowRef<f64>) -> f64 {
        let r2: f64 = target
            .iter()
            .zip(source.iter())
            .map(|(t, s)| (t - s) * (t - s))
            .sum();
        r2.powf(0.5 * self.degree as f64)
    }
}

/// Calculates the coefficients to map the points in a cell to the Chebyshev nodes of the cell.
/// # Arguments
///
/// * `interpolation_order` - Number of Chebyshev nodes per axis (e.g. `p`).
/// * `cell_point_locations` - Input points to interpolate (modified in place; shape `N × d`).
/// * `center` - Center coordinates of the cell in `d` dimensions.
/// * `length` - Side length of the cell (assumes cubic cells).
/// * `polynomial_nodes` - Evaluation matrix of Chebyshev polynomials (shape `p × p`).
/// * `dimensions` - Number of spatial dimensions (`d`).
///
/// # Returns
///
/// A matrix of interpolation coefficients (`N × p^d`), where each row contains
/// the tensor-product weights used to interpolate the corresponding input point
/// onto the Chebyshev basis of the cell.
pub fn get_approximation_coefficients(
    interpolation_order: usize,
    cell_point_locations: &mut Mat<f64>,
    center: &Vec<f64>,
    length: &f64,
    polynomial_nodes: &Mat<f64>,
    dimensions: &usize,
    evaluate_gradients: bool,
) -> ApproximationCoefficients {
    // Scale points to the [-1, 1]^d hypercube.
    cell_point_locations.row_iter_mut().for_each(|row| {
        row.iter_mut().enumerate().for_each(|(idx, element)| {
            *element = (*element - center[idx]) / (length * 0.5);
        });
    });

    let mut one_d_transfer_coefficients: Vec<Mat<f64>> = Vec::with_capacity(*dimensions);
    let mut one_d_derivative_coefficients: Option<Vec<Mat<f64>>> =
        evaluate_gradients.then(|| Vec::with_capacity(*dimensions));

    for d in 0..*dimensions as usize {
        let column_vec = cell_point_locations.col_as_slice(d);

        if evaluate_gradients {
            let (tn_x, dtn_x) = evaluate_chebyshev_polynomials(
                interpolation_order,
                cell_point_locations.nrows(),
                &column_vec,
                true,
            );
            let sn = calculate_sn(tn_x, polynomial_nodes, interpolation_order);
            let mut dsn_dx =
                calculate_dsn_dx(dtn_x.unwrap(), polynomial_nodes, interpolation_order);

            // Convert derivative from reference coord x to physical coord X:
            // x = (X - center) / (length/2)  =>  dx/dX = 2/length.
            dsn_dx
                .col_iter_mut()
                .for_each(|col| col.iter_mut().for_each(|v| *v *= 2.0 / *length));

            one_d_transfer_coefficients.push(sn);
            one_d_derivative_coefficients.as_mut().unwrap().push(dsn_dx);
        } else {
            let (tn_x, _) = evaluate_chebyshev_polynomials(
                interpolation_order,
                cell_point_locations.nrows(),
                &column_vec,
                false,
            );
            let sn = calculate_sn(tn_x, polynomial_nodes, interpolation_order);
            one_d_transfer_coefficients.push(sn);
        }
    }

    // Select the dimension once before forming the tensor-product columns.
    match *dimensions {
        1 => get_tensor_product_coefficients::<1>(
            interpolation_order,
            &one_d_transfer_coefficients,
            one_d_derivative_coefficients.as_deref(),
        ),
        2 => get_tensor_product_coefficients::<2>(
            interpolation_order,
            &one_d_transfer_coefficients,
            one_d_derivative_coefficients.as_deref(),
        ),
        3 => get_tensor_product_coefficients::<3>(
            interpolation_order,
            &one_d_transfer_coefficients,
            one_d_derivative_coefficients.as_deref(),
        ),
        _ => unreachable!("Only dimensions 1–3 are supported"),
    }
}

/// Forms tensor-product coefficients in the matrix's column-major order.
fn get_tensor_product_coefficients<const D: usize>(
    interpolation_order: usize,
    one_d_transfer_coefficients: &[Mat<f64>],
    one_d_derivative_coefficients: Option<&[Mat<f64>]>,
) -> ApproximationCoefficients {
    // The same contiguous loop handles values and derivatives. Derivatives start
    // with dS/dx, then multiply the remaining dimensions in their original order.
    fn fill_column<const D: usize, const DERIVATIVE: bool>(
        columns: [&[f64]; D],
        output: &mut [f64],
    ) {
        for (i, element) in output.iter_mut().enumerate() {
            let mut value = if DERIVATIVE { columns[0][i] } else { 1.0 };
            for d in (DERIVATIVE as usize)..D {
                value *= columns[d][i];
            }
            *element = value;
        }
    }

    let nrows = one_d_transfer_coefficients[0].nrows();
    let num_columns = interpolation_order.pow(D as u32);
    let mut transfer_coefficients = Mat::<f64>::zeros(nrows, num_columns);
    let mut gradient_coefficients =
        one_d_derivative_coefficients.map(|_| Mat::<f64>::zeros(nrows, num_columns * D));

    let mut multi_idx = [0usize; D];
    for col in 0..num_columns {
        let columns: [&[f64]; D] =
            std::array::from_fn(|d| one_d_transfer_coefficients[d].col_as_slice(multi_idx[d]));
        fill_column::<D, false>(columns, transfer_coefficients.col_as_slice_mut(col));

        if let Some(ref mut grads) = gradient_coefficients {
            let derivs = one_d_derivative_coefficients.unwrap();
            for g in 0..D {
                let derivative_columns = std::array::from_fn(|d| {
                    if d == 0 {
                        derivs[g].col_as_slice(multi_idx[g])
                    } else {
                        let axis = d - 1;
                        columns[axis + usize::from(axis >= g)]
                    }
                });
                fill_column::<D, true>(
                    derivative_columns,
                    grads.col_as_slice_mut(g * num_columns + col),
                );
            }
        }

        // The last dimension varies fastest, matching the original column order.
        for d in (0..D).rev() {
            multi_idx[d] += 1;
            if multi_idx[d] < interpolation_order {
                break;
            }
            multi_idx[d] = 0;
        }
    }

    ApproximationCoefficients {
        values: transfer_coefficients,
        gradients: gradient_coefficients,
    }
}

/// Coefficients to map points in a cell to the Chebyshev nodes of the cell.
///
/// - `values`: `N × p^d` tensor-product weights for interpolating values.
/// - `gradients`: `N × (p^d * D)` tensor-product weights for interpolating gradients.
pub struct ApproximationCoefficients {
    pub values: Mat<f64>,
    pub gradients: Option<Mat<f64>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutation_case_matches_the_lookup_tables() {
        for dimensions in 1..=3 {
            let (all_m2l_vectors, reference_m2l_vectors) = get_m2l_vectors(&dimensions);
            let (_, _, permutation_lookups, _) =
                get_permutation_lookups(&dimensions, &3, &all_m2l_vectors, &reference_m2l_vectors);

            for (index, vector) in all_m2l_vectors.row_iter().enumerate() {
                let vector: Vec<i32> = vector.iter().copied().collect();
                assert_eq!(
                    permutation_case(&vector),
                    permutation_lookups[index],
                    "{vector:?}"
                );
            }
        }
    }
}
