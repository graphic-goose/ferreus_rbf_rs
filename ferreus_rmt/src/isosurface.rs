/////////////////////////////////////////////////////////////////////////////////////////////
//
// Implements surface-following regularised marching tetrahedra extraction.
//
// Created on: 31 May 2026     Author: Daniel Owen
//
// Copyright (c) 2026, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

//! Iso-surface extraction using regularised marching tetrahedra.
//!
//! This module owns the main extraction pipeline: seed projection, wavefront expansion,
//! topology-aware vertex clustering, triangle generation, rollback of invalid clustered
//! vertices, clipping, mesh cleanup, and optional boundary closure.
//!
//! The public entry point is [`IsosurfaceBuilder`]. Most other helpers in this module operate
//! on internal row-major buffers and lattice-space `ijk` coordinates while the final result is
//! returned as a [`Mesh`].

use std::collections::{HashMap, HashSet};

use crate::{
    aabb_clipping::{bbox_eps, clip_mesh_to_aabb, facet_fully_inside_aabb},
    boundary_closure::{self, BoundaryClosure},
    constants::{
        self, EDGE_DELTAS, FACE_DIRS, FACES, MT_TABLE, OWNED_TET_EDGES, REVERSE_EDGE,
        TET_EDGE_PAIRS,
    },
    curvature_weighting,
    lattice::SampleLattice,
    mesh::Mesh,
    mesh_cleanup::clean_mesh,
    mesh_intersections,
    progress::{IsosurfaceStage, ProgressMsg, ProgressSink},
    seed_projection,
    topology::{self, TopologyCase},
};

use faer::{Mat, MatRef};
use rayon::prelude::*;

pub use crate::aabb_clipping::AABB;

/// Vertex clustering strategy used when converting edge intersections into mesh vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterMethod {
    /// No vertex clustering is performed. Raw marching tetrahedra triangles are produced.
    None,

    /// Cluster topology-compatible intersections to their arithmetic mean.
    Average,

    /// Cluster topology-compatible intersections using the local curvature estimate.
    CurvatureWeighted,
}

/// Per-lattice-sample extraction state.
#[derive(Debug, Clone, Copy)]
struct SamplePoint {
    /// Bit mask of owned lattice edges containing an isosurface intersection.
    intersections: u16,
}

impl Default for SamplePoint {
    fn default() -> Self {
        Self {
            intersections: 0u16,
        }
    }
}

/// Candidate vertex generated from one topology-compatible cluster of edge intersections.
#[derive(Debug)]
struct VertexCandidate {
    /// Proposed world-space vertex location.
    point: [f64; 3],

    /// Lattice edges represented by this clustered vertex.
    edge_endpoints: Vec<([i64; 3], [i64; 3])>,

    /// Sample point that owns this candidate.
    owner: [i64; 3],
}

/// Returns the lattice points addressed by the first `E` edge offsets from `ijk`.
#[inline]
pub fn get_edge_points<const E: usize>(ijk: &[i64; 3]) -> [[i64; 3]; E] {
    let mut corners: [[i64; 3]; E] = [<[i64; 3]>::default(); E];

    corners[0][0] = ijk[0];
    corners[0][1] = ijk[1];
    corners[0][2] = ijk[2];

    for d in 0..(E - 1) {
        let eds = EDGE_DELTAS[d];
        let corner_idx = d + 1;
        corners[corner_idx][0] = ijk[0] + eds[0] as i64;
        corners[corner_idx][1] = ijk[1] + eds[1] as i64;
        corners[corner_idx][2] = ijk[2] + eds[2] as i64;
    }

    corners
}

/// Returns `(owner, other_endpoint, owned_label)` for an edge in the 7-associated ownership map.
pub(crate) fn get_edge_owner(u: [i64; 3], v: [i64; 3]) -> Option<([i64; 3], [i64; 3], usize)> {
    let delta = [
        (v[0] - u[0]) as i8,
        (v[1] - u[1]) as i8,
        (v[2] - u[2]) as i8,
    ];
    let eid = constants::delta_to_edge(delta)?;
    if eid < 7 {
        Some((u, v, eid))
    } else {
        Some((v, u, REVERSE_EDGE[eid]))
    }
}

/// Looks up the mesh vertex assigned to the lattice edge `(u, v)`.
#[inline]
fn edge_ref_get(
    edge_ref: &HashMap<([i64; 3], usize), usize>,
    u: [i64; 3],
    v: [i64; 3],
) -> Option<usize> {
    let (owner, _other, lab) = get_edge_owner(u, v)?;
    edge_ref.get(&(owner, lab)).copied()
}

/// Stores the mesh vertex assigned to the lattice edge `(u, v)`.
#[inline]
fn edge_ref_set(
    edge_ref: &mut HashMap<([i64; 3], usize), usize>,
    u: [i64; 3],
    v: [i64; 3],
    vid: usize,
) {
    if let Some((owner, _other, lab)) = get_edge_owner(u, v) {
        edge_ref.insert((owner, lab), vid);
    }
}

/// Appends a point to the row-major vertex buffer and returns its vertex id.
#[inline]
fn push_vertex(vertices: &mut Vec<f64>, p: [f64; 3]) -> usize {
    let vid = vertices.len() / 3;
    vertices.extend_from_slice(p.as_slice());
    vid
}

/// Computes the world-space isosurface intersection point on a lattice edge.
#[inline]
pub fn edge_intersection_point(
    u: [i64; 3],
    v: [i64; 3],
    evaluated: &HashMap<[i64; 3], f64>,
    lattice: &SampleLattice,
) -> Option<[f64; 3]> {
    let vu = *evaluated.get(&u)?;
    let vv = *evaluated.get(&v)?;
    if !vu.is_finite() || !vv.is_finite() {
        return None;
    }

    let pu = lattice.ijk_to_world(u);
    let pv = lattice.ijk_to_world(v);
    Some(interpolate_points(pu, pv, lerp_alpha(vu, vv)))
}

/// Calculates the alpha weight ('t') for linearly interpolating along the edge.
#[inline]
pub fn lerp_alpha(vu: f64, vv: f64) -> f64 {
    let denom = vu - vv;
    if denom.abs() < 1e-30 {
        0.5
    } else {
        (vu / denom).clamp(0.0, 1.0)
    }
}

/// Returns the arithmetic mean of a non-empty point slice.
fn average_point(pts: &[[f64; 3]]) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for p in pts {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    let inv_n = 1.0 / (pts.len() as f64);
    [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n]
}

/// Linearly interpolates between two points.
fn interpolate_points(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

/// Returns an edge delta as signed lattice coordinates.
#[inline]
fn edge_delta(e: usize) -> [i64; 3] {
    [
        EDGE_DELTAS[e][0] as i64,
        EDGE_DELTAS[e][1] as i64,
        EDGE_DELTAS[e][2] as i64,
    ]
}

/// Adds two lattice-space coordinate triples.
#[inline]
fn add_ijk(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Cache the six marching cases per owner. Missing/non-finite tetrahedra use the empty case.
/// Only six bytes per owner are retained, rather than caching full edge coordinates.
fn tetrahedron_cases(keys: &[[i64; 3]], evaluated: &HashMap<[i64; 3], f64>) -> Vec<[u8; 6]> {
    keys.par_iter()
        .map(|key| {
            let values = get_edge_points::<8>(key)
                .map(|corner| evaluated.get(&corner).copied().filter(|v| v.is_finite()));
            OWNED_TET_EDGES.map(|[ea, eb, ec]| {
                match [values[0], values[ea + 1], values[eb + 1], values[ec + 1]] {
                    [Some(a), Some(b), Some(c), Some(d)] => [a, b, c, d]
                        .iter()
                        .enumerate()
                        .fold(0, |case, (i, v)| case | ((is_inside(*v) as u8) << i)),
                    _ => 0,
                }
            })
        })
        .collect()
}

/// Marches the owned tetrahedra for `keys`, resolving edge vertices and emitting triangle ids.
///
/// `resolve` maps lattice edges to mesh vertex ids. `emit` receives each non-degenerate triangle
/// generated from the marching-tetrahedra table.
#[inline]
fn march_tets<Resolve, Emit>(
    keys: &[[i64; 3]],
    cases: &[[u8; 6]],
    mut resolve: Resolve,
    mut emit: Emit,
) where
    Resolve: FnMut([i64; 3], [i64; 3]) -> Option<usize>,
    Emit: FnMut([usize; 3]),
{
    for (&c0, cases) in keys.iter().zip(cases) {
        for ([ea, eb, ec], &case) in OWNED_TET_EDGES.iter().zip(cases) {
            if case == 0 || case == 15 {
                continue;
            }
            let corners = [
                c0,
                add_ijk(c0, edge_delta(*ea)),
                add_ijk(c0, edge_delta(*eb)),
                add_ijk(c0, edge_delta(*ec)),
            ];

            for tri in MT_TABLE[case as usize] {
                let mut vids = [0usize; 3];
                let mut ok = true;
                for i in 0..3 {
                    let [a, b] = TET_EDGE_PAIRS[tri[i] as usize];
                    if let Some(id) = resolve(corners[a], corners[b]) {
                        vids[i] = id;
                    } else {
                        ok = false;
                        break;
                    }
                }
                // Don't keep degenerate triangles created from clustering.
                if !ok || vids[0] == vids[1] || vids[1] == vids[2] || vids[0] == vids[2] {
                    continue;
                }
                emit(vids);
            }
        }
    }
}

/// March independent owner ranges into local facet buffers, preserving owner order.
fn build_facets(
    keys: &[[i64; 3]],
    cases: &[[u8; 6]],
    edge_ref: &HashMap<([i64; 3], usize), usize>,
) -> Vec<usize> {
    let batches: Vec<Vec<usize>> = keys
        .par_chunks(512)
        .zip(cases.par_chunks(512))
        .map(|(keys, cases)| {
            let mut facets = Vec::new();
            march_tets(
                keys,
                cases,
                |u, v| edge_ref_get(edge_ref, u, v),
                |tri| facets.extend_from_slice(&tri),
            );
            facets
        })
        .collect();
    let mut facets = Vec::with_capacity(batches.iter().map(Vec::len).sum());
    for batch in batches {
        facets.extend(batch);
    }
    facets
}

/// Returns whether a scalar value lies inside the extracted isosurface.
fn is_inside(v: f64) -> bool {
    let eps = 1E-9;
    v < -eps
}

/// Replaces invalid clustered vertices with their original per-edge intersection vertices.
fn rollback_cluster_owners(
    bad_owners: HashSet<[i64; 3]>,
    owner_cluster_vertices: &mut HashMap<[i64; 3], Vec<usize>>,
    cluster_vertex_edges: &mut HashMap<usize, Vec<([i64; 3], [i64; 3])>>,
    cluster_vertex_owner: &mut HashMap<usize, [i64; 3]>,
    edge_ref: &mut HashMap<([i64; 3], usize), usize>,
    vertices: &mut Vec<f64>,
    evaluated: &HashMap<[i64; 3], f64>,
    lattice: &SampleLattice,
) -> usize {
    let mut bad_vertices = HashSet::new();
    let mut rolled_back_owner_count = 0usize;
    for owner in bad_owners {
        if let Some(owned_vids) = owner_cluster_vertices.remove(&owner) {
            if !owned_vids.is_empty() {
                rolled_back_owner_count += 1;
            }
            bad_vertices.extend(owned_vids);
        }
    }

    for vid in bad_vertices {
        let Some(edges) = cluster_vertex_edges.remove(&vid) else {
            continue;
        };
        cluster_vertex_owner.remove(&vid);

        for (u, v) in edges {
            if let Some(p) = edge_intersection_point(u, v, evaluated, lattice) {
                let split_vid = push_vertex(vertices, p);
                edge_ref_set(edge_ref, u, v, split_vid);
            }
        }
    }

    rolled_back_owner_count
}

/// Returns the 24 tetrahedra that contain a sample point.
///
/// Each tetrahedron lists its corners in marching order, with the owning sample point first.
/// A corner is `0` for the sample point itself or `1 + e` for its neighbour along edge `e`.
fn tetrahedra_around_sample_point() -> [[u8; 4]; 24] {
    let mut tets = [[0u8; 4]; 24];
    for (t, [ea, eb, ec]) in OWNED_TET_EDGES.iter().enumerate() {
        let corners = [[0i64; 3], edge_delta(*ea), edge_delta(*eb), edge_delta(*ec)];
        for j in 0..4 {
            for i in 0..4 {
                let offset = [
                    (corners[i][0] - corners[j][0]) as i8,
                    (corners[i][1] - corners[j][1]) as i8,
                    (corners[i][2] - corners[j][2]) as i8,
                ];
                tets[t * 4 + j][i] = match constants::delta_to_edge(offset) {
                    Some(edge) => 1 + edge as u8,
                    None => 0,
                };
            }
        }
    }
    tets
}

/// Mesh vertex a lattice edge intersection currently resolves to: its candidate, and the
/// intersection's own edge when that candidate has been split back into separate vertices.
type TentativeVertex = (usize, Option<([i64; 3], usize)>);

/// Returns whether a clustered candidate would put more than two triangles on a mesh edge.
///
/// Every triangle that uses the clustered vertex comes from a tetrahedron containing the
/// candidate's sample point, so only those 24 tetrahedra are marched. The triangles are counted
/// against the current state of the surrounding candidates, given by `split`.
fn cluster_has_non_manifold_edge(
    candidate_id: usize,
    candidates: &[VertexCandidate],
    candidate_ref: &HashMap<([i64; 3], usize), usize>,
    split: &[bool],
    sample_points: &HashMap<[i64; 3], SamplePoint>,
    evaluated: &HashMap<[i64; 3], f64>,
    tets: &[[u8; 4]; 24],
) -> bool {
    let owner = candidates[candidate_id].owner;
    let mut points = [owner; 15];
    for e in 0..14 {
        points[e + 1] = add_ijk(owner, edge_delta(e));
    }
    let values = points.map(|p| evaluated.get(&p).copied().filter(|v| v.is_finite()));

    let cluster: TentativeVertex = (candidate_id, None);
    let mut edge_counts: Vec<(TentativeVertex, usize)> = Vec::new();

    for tet in tets {
        // Only tetrahedra owned by a sample point are marched when the facets are built.
        if !sample_points.contains_key(&points[tet[0] as usize]) {
            continue;
        }
        let corner_values = tet.map(|c| values[c as usize]);
        let [Some(a), Some(b), Some(c), Some(d)] = corner_values else {
            continue;
        };
        let case = [a, b, c, d]
            .iter()
            .enumerate()
            .fold(0usize, |case, (i, v)| {
                case | ((is_inside(*v) as usize) << i)
            });

        for tri in MT_TABLE[case] {
            let mut ids = [cluster; 3];
            let mut ok = true;
            for i in 0..3 {
                let [a, b] = TET_EDGE_PAIRS[tri[i] as usize];
                let key = get_edge_owner(points[tet[a] as usize], points[tet[b] as usize])
                    .map(|(owner, _other, lab)| (owner, lab));
                match key.and_then(|key| candidate_ref.get(&key).map(|id| (key, *id))) {
                    Some((key, id)) => ids[i] = (id, split[id].then_some(key)),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || ids[0] == ids[1] || ids[1] == ids[2] || ids[0] == ids[2] {
                continue;
            }
            if !ids.contains(&cluster) {
                continue;
            }
            for id in ids {
                if id == cluster {
                    continue;
                }
                match edge_counts.iter_mut().find(|(other, _)| *other == id) {
                    Some((_, count)) => {
                        *count += 1;
                        if *count > 2 {
                            return true;
                        }
                    }
                    None => edge_counts.push((id, 1)),
                }
            }
        }
    }

    false
}

/// Finds the clustered candidates that have to be split to keep every mesh edge manifold.
///
/// A cluster is split when it would put more than two triangles on a mesh edge. Splitting a
/// cluster changes the edges of the clusters around it, so those are tested again until no
/// further cluster fails.
fn find_non_manifold_clusters(
    candidates: &[VertexCandidate],
    candidate_ref: &HashMap<([i64; 3], usize), usize>,
    sample_points: &HashMap<[i64; 3], SamplePoint>,
    evaluated: &HashMap<[i64; 3], f64>,
) -> Vec<bool> {
    let tets = tetrahedra_around_sample_point();
    let mut split = vec![false; candidates.len()];
    let mut to_test: Vec<usize> = (0..candidates.len())
        .filter(|&id| candidates[id].edge_endpoints.len() > 1)
        .collect();

    while !to_test.is_empty() {
        let failed: Vec<usize> = to_test
            .par_iter()
            .copied()
            .filter(|&id| {
                cluster_has_non_manifold_edge(
                    id,
                    candidates,
                    candidate_ref,
                    &split,
                    sample_points,
                    evaluated,
                    &tets,
                )
            })
            .collect();

        for &id in &failed {
            split[id] = true;
        }

        // Only clusters on the edges of a split sample point or its neighbours can be affected.
        let mut affected = HashSet::new();
        for &id in &failed {
            let owner = candidates[id].owner;
            for p in 0..15 {
                let point = if p == 0 {
                    owner
                } else {
                    add_ijk(owner, edge_delta(p - 1))
                };
                for e in 0..14 {
                    let Some((edge_owner, _other, lab)) =
                        get_edge_owner(point, add_ijk(point, edge_delta(e)))
                    else {
                        continue;
                    };
                    if let Some(&other) = candidate_ref.get(&(edge_owner, lab)) {
                        if !split[other] && candidates[other].edge_endpoints.len() > 1 {
                            affected.insert(other);
                        }
                    }
                }
            }
        }
        to_test = affected.into_iter().collect();
    }

    split
}

/// Largest refinement step of a vertex, as a fraction of the smallest altitude of its facets.
const MAX_STEP_ALTITUDE_FRACTION: f64 = 0.5;

/// Moves mesh vertices onto `f(x) = isovalue` with Newton steps along the gradient.
///
/// Each pass evaluates the function and its gradient once for all the movable vertices.
/// Vertices on the AABB boundary stay where they are so the clipped boundary remains planar, as
/// do vertices whose step would be longer than `max_step` or would take them onto or outside the
/// boundary. Long steps occur where the gradient is close to zero and the Newton step cannot be
/// trusted.
///
/// Refinement runs after the cluster rollbacks, so a refined position is never discarded by
/// unclustering. Moving vertices leaves the connectivity alone, so it cannot create non-manifold
/// edges, but it could make facets intersect. Any refined vertex of a facet that ends up
/// intersecting another is therefore put back where it was before refinement. Returns the number
/// of vertices put back.
fn refine_vertices(
    vertices: &mut [f64],
    facets: &[usize],
    passes: usize,
    isovalue: f64,
    extents: AABB<f64>,
    bbox_eps: f64,
    max_step: f64,
    gradient_fn: &mut dyn FnMut(MatRef<f64>) -> (Mat<f64>, Mat<f64>),
) -> usize {
    let is_interior = |p: &[f64]| {
        (0..3).all(|axis| {
            p[axis] > extents.min_corner[axis] + bbox_eps
                && p[axis] < extents.max_corner[axis] - bbox_eps
        })
    };

    let movable: Vec<usize> = (0..vertices.len() / 3)
        .filter(|&vid| is_interior(&vertices[vid * 3..vid * 3 + 3]))
        .collect();
    if movable.is_empty() {
        return 0;
    }

    let unrefined = vertices.to_vec();
    let max_step_sq = max_step * max_step;
    let mut step_limits = vec![0.0f64; vertices.len() / 3];
    for _ in 0..passes {
        // A vertex that moves further than the triangles around it are wide can fold them over
        // each other, so each step is limited to a fraction of the smallest altitude of the
        // facets that use the vertex.
        step_limits.fill(f64::INFINITY);
        for facet in facets.chunks_exact(3) {
            let [a, b, c] = [facet[0], facet[1], facet[2]].map(|vid| {
                [
                    vertices[vid * 3],
                    vertices[vid * 3 + 1],
                    vertices[vid * 3 + 2],
                ]
            });
            let edges = [
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - b[0], c[1] - b[1], c[2] - b[2]],
                [a[0] - c[0], a[1] - c[1], a[2] - c[2]],
            ];
            let normal = [
                edges[0][1] * edges[1][2] - edges[0][2] * edges[1][1],
                edges[0][2] * edges[1][0] - edges[0][0] * edges[1][2],
                edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0],
            ];
            let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let longest_edge = edges.map(norm).into_iter().fold(0.0, f64::max);
            let min_altitude = if longest_edge > 0.0 {
                norm(normal) / longest_edge
            } else {
                0.0
            };
            for &vid in facet {
                step_limits[vid] = step_limits[vid].min(MAX_STEP_ALTITUDE_FRACTION * min_altitude);
            }
        }

        let targets = Mat::from_fn(movable.len(), 3, |i, axis| vertices[movable[i] * 3 + axis]);
        let (values, gradients) = gradient_fn(targets.as_ref());

        for (i, &vid) in movable.iter().enumerate() {
            let residual = values[(i, 0)] - isovalue;
            let g = [gradients[(i, 0)], gradients[(i, 1)], gradients[(i, 2)]];
            let g_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];

            // The step is -residual * g / |g|^2, so its squared length is residual^2 / |g|^2.
            let step_sq = residual * residual / g_sq;
            if !step_sq.is_finite() || step_sq > max_step_sq {
                continue;
            }

            let step = step_sq.sqrt();
            let limit = step_limits[vid];
            if !(limit > 0.0) {
                continue;
            }
            let scale = residual / g_sq * (limit / step).min(1.0);
            let p = &mut vertices[vid * 3..vid * 3 + 3];
            let moved = [
                p[0] - scale * g[0],
                p[1] - scale * g[1],
                p[2] - scale * g[2],
            ];
            if is_interior(&moved) {
                p.copy_from_slice(&moved);
            }
        }
    }

    // Restoring a vertex changes its facets, so repeat until no refined vertex is involved in an
    // intersection. Intersections that were present before refinement are left as they were.
    let nverts = vertices.len() / 3;
    let nfacets = facets.len() / 3;
    let mut restored_count = 0usize;
    loop {
        let intersecting_tris = mesh_intersections::get_intersecting_triangles(
            MatRef::from_row_major_slice(vertices, nverts, 3),
            MatRef::from_row_major_slice(facets, nfacets, 3),
        );

        let mut restored_any = false;
        for tri_idx in intersecting_tris {
            for &vid in &facets[tri_idx * 3..tri_idx * 3 + 3] {
                let range = vid * 3..vid * 3 + 3;
                if vertices[range.clone()] != unrefined[range.clone()] {
                    vertices[range.clone()].copy_from_slice(&unrefined[range]);
                    restored_any = true;
                    restored_count += 1;
                }
            }
        }

        if !restored_any {
            break;
        }
    }

    restored_count
}

/// Emits a structured progress update if a sink was provided.
#[inline]
fn emit_progress(
    progress_callback: Option<&dyn ProgressSink>,
    isovalue: f64,
    stage: IsosurfaceStage,
    progress: f64,
) {
    if let Some(sink) = progress_callback {
        sink.emit(ProgressMsg::IsosurfaceProgress {
            isovalue,
            stage,
            progress,
        });
    }
}

/// Emits a text progress message if a sink was provided.
#[inline]
fn emit_message(progress_callback: Option<&dyn ProgressSink>, message: impl Into<String>) {
    if let Some(sink) = progress_callback {
        sink.emit(ProgressMsg::Message {
            message: message.into(),
        });
    }
}

/// Gradient callback: returns the function values and their gradients at the given points.
type GradientFn<'a> = dyn FnMut(MatRef<f64>) -> (Mat<f64>, Mat<f64>) + 'a;

/// Builder for extracting isosurfaces from an implicit function using regularised marching
/// tetrahedra.
///
/// The required inputs are given to [`IsosurfaceBuilder::new`] and everything else has a default
/// that can be changed with the setter methods. [`IsosurfaceBuilder::build`] extracts the
/// surface for one isovalue and [`IsosurfaceBuilder::build_many`] for several.
///
/// Seeds are projected onto `f(x) = isovalue`, then used to expand a surface-following wavefront
/// through the tetrahedral lattice defined by the extents and resolution. Seeds, callback inputs,
/// callback gradients, extents and returned vertices are all expressed in world coordinates.
///
/// | Option | Default |
/// |---|---|
/// | [`gradient_fn`](Self::gradient_fn) | gradients estimated by central differences |
/// | [`sampling_transform`](Self::sampling_transform) | the default lattice |
/// | [`cluster_method`](Self::cluster_method) | [`ClusterMethod::CurvatureWeighted`] |
/// | [`refinement_passes`](Self::refinement_passes) | `1` |
/// | [`boundary_closure`](Self::boundary_closure) | [`BoundaryClosure::None`] |
/// | [`progress_callback`](Self::progress_callback) | no progress reporting |
pub struct IsosurfaceBuilder<'a, F>
where
    F: FnMut(MatRef<f64>) -> Mat<f64>,
{
    seed_points: MatRef<'a, f64>,
    extents: &'a [f64],
    resolution: f64,
    isosurface_fn: &'a mut F,
    gradient_fn: Option<&'a mut GradientFn<'a>>,
    sampling_transform: Option<MatRef<'a, f64>>,
    cluster_method: ClusterMethod,
    refinement_passes: usize,
    boundary_closure: BoundaryClosure,
    progress_callback: Option<&'a dyn ProgressSink>,
}

impl<'a, F> IsosurfaceBuilder<'a, F>
where
    F: FnMut(MatRef<f64>) -> Mat<f64>,
{
    /// Creates a new builder with the required inputs:
    /// - `seed_points`: an `N x 3` matrix of points on, or near, the target isosurface.
    /// - `extents`: the axis-aligned bounding box `[xmin, ymin, zmin, xmax, ymax, zmax]` to
    ///   extract the isosurface within.
    /// - `resolution`: the maximum nominal world-space sampling distance. This is not a maximum
    ///   output triangle-edge length.
    /// - `isosurface_fn`: the implicit function, returning one scalar value per input point.
    pub fn new(
        seed_points: MatRef<'a, f64>,
        extents: &'a [f64],
        resolution: f64,
        isosurface_fn: &'a mut F,
    ) -> Self {
        Self {
            seed_points,
            extents,
            resolution,
            isosurface_fn,
            gradient_fn: None,
            sampling_transform: None,
            cluster_method: ClusterMethod::CurvatureWeighted,
            refinement_passes: 1,
            boundary_closure: BoundaryClosure::None,
            progress_callback: None,
        }
    }

    /// Sets a callback returning the function values and their gradients.
    ///
    /// It is used for seed projection and vertex refinement. Without it, gradients are estimated
    /// by central differences of the implicit function.
    pub fn gradient_fn(mut self, gradient_fn: &'a mut GradientFn<'a>) -> Self {
        self.gradient_fn = Some(gradient_fn);
        self
    }

    /// Sets an affine transform applied to the sampling lattice to control its orientation and
    /// relative spacing.
    ///
    /// Provide the 3 x 3 linear part of the transform from world coordinates to sampling
    /// coordinates. The resolution controls the overall sampling distance, so uniform scaling of
    /// the transform has no effect.
    ///
    /// This is useful for surfaces with a strong directional trend. Aligning the lattice with the
    /// structure allows finer sampling across thin features and coarser sampling along smoother
    /// directions.
    pub fn sampling_transform(mut self, sampling_transform: MatRef<'a, f64>) -> Self {
        self.sampling_transform = Some(sampling_transform);
        self
    }

    /// Sets how topology-compatible edge intersections are combined into mesh vertices.
    pub fn cluster_method(mut self, cluster_method: ClusterMethod) -> Self {
        self.cluster_method = cluster_method;
        self
    }

    /// Sets the number of times the mesh vertices are moved onto `f(x) = isovalue` after
    /// meshing. `0` disables refinement.
    ///
    /// Vertices are first placed by linear interpolation along the lattice edges, which leaves
    /// them slightly off the isosurface wherever the function is curved between samples. Each
    /// pass evaluates the function and its gradient once at every vertex and takes a Newton step
    /// along the gradient. Vertices on the AABB boundary are never moved, and no vertex moves
    /// further than half the resolution in a pass.
    pub fn refinement_passes(mut self, refinement_passes: usize) -> Self {
        self.refinement_passes = refinement_passes;
        self
    }

    /// Sets whether clipped AABB boundaries are closed.
    pub fn boundary_closure(mut self, boundary_closure: BoundaryClosure) -> Self {
        self.boundary_closure = boundary_closure;
        self
    }

    /// Sets a sink that receives progress updates during extraction.
    pub fn progress_callback(mut self, progress_callback: &'a dyn ProgressSink) -> Self {
        self.progress_callback = Some(progress_callback);
        self
    }

    /// Extracts the isosurface `f(x) = isovalue`.
    pub fn build(&mut self, isovalue: f64) -> Mesh {
        let gradient_fn: Option<&mut GradientFn<'_>> = match self.gradient_fn.as_mut() {
            Some(gradient_fn) => Some(&mut **gradient_fn),
            None => None,
        };

        build_isosurface(
            self.seed_points,
            self.extents,
            self.resolution,
            self.sampling_transform,
            isovalue,
            &mut *self.isosurface_fn,
            gradient_fn,
            self.cluster_method,
            self.refinement_passes,
            self.boundary_closure,
            self.progress_callback,
        )
    }

    /// Extracts one isosurface for each of `isovalues`, in order.
    pub fn build_many(&mut self, isovalues: &[f64]) -> Vec<Mesh> {
        isovalues
            .iter()
            .map(|&isovalue| self.build(isovalue))
            .collect()
    }
}

/// Extracts one isosurface. See [`IsosurfaceBuilder`] for the meaning of the inputs.
fn build_isosurface<F>(
    seed_points: MatRef<f64>,
    extents: &[f64],
    resolution: f64,
    sampling_transform: Option<MatRef<'_, f64>>,
    isovalue: f64,
    isosurface_fn: &mut F,
    mut gradient_fn: Option<&mut GradientFn<'_>>,
    cluster_method: ClusterMethod,
    refinement_passes: usize,
    boundary_closure: BoundaryClosure,
    progress_callback: Option<&dyn ProgressSink>,
) -> Mesh
where
    F: FnMut(MatRef<f64>) -> Mat<f64>,
{
    assert_eq!(extents.len(), 6, "extents must have length 6");
    let extents = AABB {
        min_corner: [extents[0], extents[1], extents[2]],
        max_corner: [extents[3], extents[4], extents[5]],
    };
    let lattice = SampleLattice::new(resolution, extents, sampling_transform);
    let bbox_eps = bbox_eps(extents);
    let mut vertices: Vec<f64> = Vec::new();
    let mut edge_ref: HashMap<([i64; 3], usize), usize> = HashMap::new();

    emit_progress(
        progress_callback,
        isovalue,
        IsosurfaceStage::ProjectingSeeds,
        0.0,
    );

    // Project the seed points to the level-set isosurface.
    let mut wavefront = if let Some(gradient_fn) = gradient_fn.as_deref_mut() {
        seed_projection::get_unique_seed_point_ijks(seed_points, gradient_fn, &lattice, isovalue)
    } else {
        let mut gradient_fn = |targets: MatRef<f64>| {
            seed_projection::central_difference_values_and_gradients(
                targets,
                isosurface_fn,
                &lattice,
            )
        };

        seed_projection::get_unique_seed_point_ijks(
            seed_points,
            &mut gradient_fn,
            &lattice,
            isovalue,
        )
    };

    let mut sample_points: HashMap<[i64; 3], SamplePoint> = HashMap::new();
    let mut seen_cells = wavefront.clone();
    let mut evaluated: HashMap<[i64; 3], f64> = HashMap::new();

    emit_progress(
        progress_callback,
        isovalue,
        IsosurfaceStage::ExpandingWavefront,
        0.05,
    );

    // Wavefront expansion
    while !wavefront.is_empty() {
        let mut next_wavefront: HashSet<[i64; 3]> = HashSet::new();
        let mut unevaluated_world: Vec<f64> = Vec::new();
        let mut unevaluated_ijk: Vec<[i64; 3]> = Vec::new();
        let mut pending = HashSet::new();

        // Since the main use-case for this crate is RBF evaluations, which can be expensive,
        // it's far more efficient to collect all the unnevaluated sample points in each wavefront
        // iteration and perform a batch evaluation.
        for cell in &wavefront {
            sample_points.entry(*cell).or_insert(SamplePoint::default());
            let corners = get_edge_points::<8>(cell);
            for corner in corners {
                if !evaluated.contains_key(&corner) && pending.insert(corner) {
                    unevaluated_ijk.push(corner);
                    unevaluated_world.extend_from_slice(lattice.ijk_to_world(corner).as_slice());
                }
            }
        }

        if !unevaluated_ijk.is_empty() {
            let nrows = unevaluated_ijk.len();
            let evaluated_values =
                isosurface_fn(MatRef::from_row_major_slice(&unevaluated_world, nrows, 3));
            for (ijk, val) in unevaluated_ijk.iter().zip(evaluated_values.row_iter()) {
                evaluated.insert(*ijk, val[0] - isovalue);
            }
        }

        for cell in &wavefront {
            let corners = get_edge_points::<8>(&cell);
            let corner_vals = corners.map(|c| *evaluated.get(&c).unwrap());
            let s0 = corner_vals[0];
            let inside0 = is_inside(s0);

            let mut cell_has_intersections = false;

            // Mark edge intersections on closest sample point
            for corner_idx in 1..8usize {
                let s1 = corner_vals[corner_idx];
                let inside1 = is_inside(s1);
                if inside0 == inside1 {
                    continue;
                }

                let eid = corner_idx - 1;
                let t = s0 / (s0 - s1);

                let nbr_key = corners[corner_idx];
                let rev = REVERSE_EDGE[eid];

                if t < 0.5 {
                    sample_points.get_mut(cell).unwrap().intersections |= 1u16 << eid;
                } else {
                    sample_points
                        .entry(nbr_key)
                        .or_insert(SamplePoint::default())
                        .intersections |= 1u16 << rev;
                }

                cell_has_intersections = true;
            }

            if !cell_has_intersections {
                continue;
            }

            // Expand the wavefront across faces with intersections
            for (face_ids, d) in FACES.iter().zip(FACE_DIRS.iter()) {
                let mut any_inside = false;
                let mut any_outside = false;

                for id in face_ids {
                    if is_inside(corner_vals[*id]) {
                        any_inside = true;
                    } else {
                        any_outside = true;
                    }
                }

                if !(any_inside && any_outside) {
                    continue;
                }

                let nbr = [
                    cell[0] + d[0] as i64,
                    cell[1] + d[1] as i64,
                    cell[2] + d[2] as i64,
                ];

                let mut any_inbounds = false;

                let nbr_corners = get_edge_points::<8>(&nbr);

                for c in nbr_corners {
                    if lattice.extraction_ijk_inbounds(c) {
                        any_inbounds = true;
                        break;
                    }
                }
                if !any_inbounds {
                    continue;
                }

                if seen_cells.contains(&nbr) {
                    continue;
                }

                seen_cells.insert(nbr);
                sample_points.entry(nbr).or_insert(SamplePoint::default());
                next_wavefront.insert(nbr);
            }
        }
        wavefront = next_wavefront;
    }
    drop(seen_cells);

    // Evaluate any missing lattice points connected to lattice points with intersections for topology tests.
    let mut missing: HashMap<[i64; 3], [f64; 3]> = HashMap::new();

    for (ijk, point) in sample_points.iter() {
        if point.intersections == 0 {
            continue;
        }

        if !evaluated.contains_key(ijk) {
            missing.insert(*ijk, lattice.ijk_to_world(*ijk));
        }

        for [di, dj, dk] in EDGE_DELTAS {
            let edge = [ijk[0] + di as i64, ijk[1] + dj as i64, ijk[2] + dk as i64];
            if !evaluated.contains_key(&edge) {
                missing.insert(edge, lattice.ijk_to_world(edge));
            }
        }
    }

    if !missing.is_empty() {
        let missing_items: Vec<([i64; 3], [f64; 3])> =
            missing.iter().map(|(k, v)| (*k, *v)).collect();
        let nrows = missing_items.len();
        let missing_worlds: Vec<f64> = missing_items.iter().flat_map(|(_k, v)| *v).collect();
        let missing_values = isosurface_fn(MatRef::from_row_major_slice(&missing_worlds, nrows, 3));
        for ((ijk, _world), val) in missing_items.iter().zip(missing_values.row_iter()) {
            evaluated.insert(*ijk, val[0] - isovalue);
        }
    }
    drop(missing);

    emit_progress(
        progress_callback,
        isovalue,
        IsosurfaceStage::ClusteringVertices,
        0.7,
    );

    let keys: Vec<[i64; 3]> = sample_points.keys().copied().collect();
    // Each chunk reads immutable lattice state and owns its candidates and statistics.
    let candidate_batches: Vec<_> = keys
        .par_chunks(512)
        .map(|keys| {
            let mut candidates = Vec::new();
            let mut counts = [0usize; 5];
            // Cluster the near intersections for each sample point.
            for ijk in keys {
                let sample = sample_points.get(ijk).unwrap();
                let intersections = sample.intersections;

                if intersections == 0 {
                    continue;
                }

                let should_cluster = !matches!(cluster_method, ClusterMethod::None);

                let topology_result =
                    topology::test_topology(intersections, should_cluster, *ijk, &evaluated);

                match topology_result.case {
                    TopologyCase::ClosedSurface => counts[0] += 1,
                    TopologyCase::MultiHole => counts[1] += 1,
                    TopologyCase::FlatHole => counts[2] += 1,
                    TopologyCase::MultiSurface => counts[3] += 1,
                    TopologyCase::SimpleSurface => counts[4] += 1,
                    _ => {}
                }

                for cluster in topology_result.iter_clusters() {
                    let mut edge_endpoints: Vec<([i64; 3], [i64; 3])> =
                        Vec::with_capacity(cluster.edges.len());
                    let mut pts: Vec<[f64; 3]> = Vec::new();

                    for &edge in &cluster.edges {
                        let [di, dj, dk] = EDGE_DELTAS[edge as usize];

                        let nbr = [ijk[0] + di as i64, ijk[1] + dj as i64, ijk[2] + dk as i64];

                        if let Some(interpolated_point) =
                            edge_intersection_point(*ijk, nbr, &evaluated, &lattice)
                        {
                            edge_endpoints.push((*ijk, nbr));
                            pts.push(interpolated_point);
                        }
                    }

                    if pts.len() == 0 {
                        continue;
                    }

                    let candidate = match cluster_method {
                        ClusterMethod::CurvatureWeighted => {
                            curvature_weighting::curvature_weighted_cluster_point(
                                edge_endpoints.as_slice(),
                                &evaluated,
                                &lattice,
                            )
                            .unwrap_or_else(|| {
                                if pts.len() == 1 {
                                    pts[0]
                                } else {
                                    average_point(&pts)
                                }
                            })
                        }
                        ClusterMethod::Average | ClusterMethod::None => {
                            if pts.len() == 1 {
                                pts[0]
                            } else {
                                average_point(&pts)
                            }
                        }
                    };
                    candidates.push(VertexCandidate {
                        point: candidate,
                        edge_endpoints,
                        owner: *ijk,
                    });
                }
            }
            (candidates, counts)
        })
        .collect();
    let mut candidates: Vec<VertexCandidate> =
        Vec::with_capacity(candidate_batches.iter().map(|(batch, _)| batch.len()).sum());
    let mut counts = [0usize; 5];
    for (batch, batch_counts) in candidate_batches {
        candidates.extend(batch);
        for i in 0..5 {
            counts[i] += batch_counts[i];
        }
    }
    let [
        num_closed_surface,
        num_multi_hole,
        num_flat_hole,
        num_multi_surface,
        num_simple_surface,
    ] = counts;
    let mut candidate_ref = HashMap::new();
    for (candidate_id, candidate) in candidates.iter().enumerate() {
        for &(u, v) in &candidate.edge_endpoints {
            if let Some((owner, _other, lab)) = get_edge_owner(u, v) {
                candidate_ref.insert((owner, lab), candidate_id);
            }
        }
    }
    emit_message(
        progress_callback,
        format!(
            "Closed surfaces: {num_closed_surface}\n\
            Multi-holes: {num_multi_hole}\n\
            Flat holes: {num_flat_hole}\n\
            Multi-surfaces: {num_multi_surface}\n\
            Simple surfaces: {num_simple_surface}"
        ),
    );

    emit_progress(
        progress_callback,
        isovalue,
        IsosurfaceStage::BuildingFacets,
        0.82,
    );

    // The paper suggests the topology tests should guarantee that clustering of near-intersections
    // that pass the topology tests won't produce non-manifold edges. However, from testing with
    // various real-world RBF datasets this doesn't always prove to be true, unfortunately.
    // So each cluster is also tested against the candidates around its sample point, and any
    // cluster that would generate a non-manifold edge is split back to its raw unclustered
    // vertices.
    let split_candidates =
        find_non_manifold_clusters(&candidates, &candidate_ref, &sample_points, &evaluated);
    drop(sample_points);
    drop(candidate_ref);

    let split_count = split_candidates.iter().filter(|split| **split).count();
    emit_message(
        progress_callback,
        format!("Split {split_count} clusters from non-manifold edges."),
    );

    let tet_cases = tetrahedron_cases(&keys, &evaluated);

    let mut cluster_vertex_edges: HashMap<usize, Vec<([i64; 3], [i64; 3])>> = HashMap::new();
    let mut cluster_vertex_owner: HashMap<usize, [i64; 3]> = HashMap::new();
    let mut owner_cluster_vertices: HashMap<[i64; 3], Vec<usize>> = HashMap::new();

    for (candidate_id, candidate) in candidates.into_iter().enumerate() {
        if split_candidates[candidate_id] {
            for (u, v) in &candidate.edge_endpoints {
                if let Some(p) = edge_intersection_point(*u, *v, &evaluated, &lattice) {
                    let vid = push_vertex(&mut vertices, p);
                    edge_ref_set(&mut edge_ref, *u, *v, vid);
                }
            }
        } else {
            let vid = push_vertex(&mut vertices, candidate.point);
            for (u, v) in &candidate.edge_endpoints {
                edge_ref_set(&mut edge_ref, *u, *v, vid);
            }
            if candidate.edge_endpoints.len() > 1 {
                cluster_vertex_edges.insert(vid, candidate.edge_endpoints);
                cluster_vertex_owner.insert(vid, candidate.owner);
                owner_cluster_vertices
                    .entry(candidate.owner)
                    .or_default()
                    .push(vid);
            }
        }
    }
    drop(split_candidates);
    let mut facets = build_facets(&keys, &tet_cases, &edge_ref);

    // Similar to the case with non-manifold edges, in some tested scenarios clustering can cause
    // self-intersections in highly complex geometry. So we also need to test for self-intersections.
    // As with the non-manifold edges, any clusters that generate self-intersections are simply
    // unclustered back to their raw unclustered vertices.
    let mut self_intersection_rollback_count = 0usize;

    if !cluster_vertex_edges.is_empty() && !facets.is_empty() {
        let nverts = vertices.len() / 3;
        let mut inside_facets = Vec::with_capacity(facets.len());
        let mut inside_to_original = Vec::with_capacity(facets.len() / 3);
        for tri_idx in 0..(facets.len() / 3) {
            if !facet_fully_inside_aabb(&vertices, &facets, tri_idx, extents, bbox_eps) {
                continue;
            }

            let base = tri_idx * 3;
            inside_facets.extend_from_slice(&facets[base..base + 3]);
            inside_to_original.push(tri_idx);
        }

        let nfacets = inside_facets.len() / 3;

        let intersecting_tris = mesh_intersections::get_intersecting_triangles(
            MatRef::from_row_major_slice(vertices.as_slice(), nverts, 3),
            MatRef::from_row_major_slice(inside_facets.as_slice(), nfacets, 3),
        );

        if !intersecting_tris.is_empty() {
            let mut bad_owners = HashSet::new();
            for filtered_tri_idx in intersecting_tris {
                let tri_idx = inside_to_original[filtered_tri_idx];
                let base = tri_idx * 3;
                if base + 2 >= facets.len() {
                    continue;
                }

                let tri_vids = [facets[base], facets[base + 1], facets[base + 2]];
                for vid in tri_vids {
                    if let Some(owner) = cluster_vertex_owner.get(&vid) {
                        bad_owners.insert(*owner);
                    }
                }
            }

            if !bad_owners.is_empty() {
                let rolled_back_count = rollback_cluster_owners(
                    bad_owners,
                    &mut owner_cluster_vertices,
                    &mut cluster_vertex_edges,
                    &mut cluster_vertex_owner,
                    &mut edge_ref,
                    &mut vertices,
                    &evaluated,
                    &lattice,
                );
                if rolled_back_count > 0 {
                    self_intersection_rollback_count += rolled_back_count;

                    facets = build_facets(&keys, &tet_cases, &edge_ref);
                }
            }

            emit_message(
                progress_callback,
                format!(
                    "Rolled back {self_intersection_rollback_count} sample points from self-intersections."
                ),
            );
        }
    }

    // Extraction state is no longer needed. Release it before allocating clipped/cleaned buffers.
    drop(tet_cases);
    drop(keys);
    drop(evaluated);
    drop(edge_ref);
    drop(cluster_vertex_edges);
    drop(cluster_vertex_owner);
    drop(owner_cluster_vertices);

    // Clip the facets to the axis-aligned bounding box extents, to ensure a clean cut.
    let (vertices, facets) = clip_mesh_to_aabb(vertices, facets, extents, bbox_eps);

    emit_progress(
        progress_callback,
        isovalue,
        IsosurfaceStage::CleaningMesh,
        0.94,
    );

    // Clean the mesh to remove any vertices that are now unused after unclustering of problematic
    // sample points, as well as removing any single floating triangles.
    let (mut vertices, facets) = clean_mesh(vertices, facets, bbox_eps);

    // Linear interpolation along the lattice edges leaves the vertices slightly off the
    // isosurface wherever the function is curved between samples, so move them onto it.
    if refinement_passes > 0 {
        let max_step = 0.5 * resolution;
        let restored_count = match gradient_fn {
            Some(gradient_fn) => refine_vertices(
                &mut vertices,
                &facets,
                refinement_passes,
                isovalue,
                extents,
                bbox_eps,
                max_step,
                gradient_fn,
            ),
            None => {
                let mut gradient_fn = |targets: MatRef<f64>| {
                    seed_projection::central_difference_values_and_gradients(
                        targets,
                        isosurface_fn,
                        &lattice,
                    )
                };
                refine_vertices(
                    &mut vertices,
                    &facets,
                    refinement_passes,
                    isovalue,
                    extents,
                    bbox_eps,
                    max_step,
                    &mut gradient_fn,
                )
            }
        };

        emit_message(
            progress_callback,
            format!("Restored {restored_count} refined vertices from self-intersections."),
        );
    }

    emit_progress(
        progress_callback,
        isovalue,
        IsosurfaceStage::BoundaryClosure,
        0.97,
    );

    // Perform boundary closure using the requested method.
    let (vertices, facets) = boundary_closure::cap_mesh_to_aabb(
        vertices,
        facets,
        extents,
        resolution,
        boundary_closure,
        bbox_eps,
    );
    let nverts = vertices.len() / 3;
    let nfacets = facets.len() / 3;
    let vertices = MatRef::from_row_major_slice(vertices.as_slice(), nverts, 3).to_owned();
    let facets = MatRef::from_row_major_slice(facets.as_slice(), nfacets, 3).cloned();

    emit_progress(progress_callback, isovalue, IsosurfaceStage::Finished, 1.0);

    Mesh { vertices, facets }
}
