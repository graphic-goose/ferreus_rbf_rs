/////////////////////////////////////////////////////////////////////////////////////////////
//
// Constructs linear Morton-encoded trees used as the spatial hierarchy for BBFMM.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use std::collections::{HashMap, HashSet, VecDeque};

use super::{
    bbfmm::{Dimensions, FmmError, TreeLists},
    morton, morton_constants,
};
use crate::{EvaluationTargets, target_refinement::TargetRefinement};
use faer::MatRef;
use rayon::prelude::*;

pub fn build_tree(
    points: MatRef<f64>,
    center: &Vec<f64>,
    radius: f64,
    max_points_per_cell: usize,
    store_empty_leaves: bool,
    depth: &mut u64,
    dimensions: Dimensions,
    interpolation_order: usize,
    targets: Option<EvaluationTargets<'_>>,
    breakpoint: Option<f64>,
) -> TreeLists {
    let displacement: Vec<f64> = center.iter().map(|&c| c - radius).collect();

    let refinement = if store_empty_leaves {
        targets.map(|targets| {
            TargetRefinement::new(
                points,
                center,
                radius,
                dimensions,
                interpolation_order,
                max_points_per_cell,
                targets,
            )
        })
    } else {
        None
    };
    let mut all_nodes = HashSet::from([0]);
    let mut leaf_nodes = HashSet::new();
    let mut children = HashMap::new();
    let mut level_cells_map = HashMap::from([(0, vec![0])]);
    let mut cells_point_indices: HashMap<u64, Vec<usize>> =
        HashMap::from([(0, (0..points.nrows()).collect())]);
    let mut leaf_source_indices = HashMap::new();
    let mut key_to_index_map = HashMap::from([(0, 0)]);
    let mut active_cells = VecDeque::from([0]);

    let mut current_level = 0;

    // A tree that stores empty leaves and has no targets to guide it is evaluated at points
    // that are not known yet. A target in a leaf is summed directly with every source in
    // the leaf's same-level neighbours, so a large leaf beside dense sources would make
    // each of its targets very expensive. Such leaves are split until their neighbourhood
    // holds no more than twice the sources of a full leaf among full leaves.
    let neighbourhood_limit = (store_empty_leaves && refinement.is_none())
        .then(|| 2 * 3usize.pow(dimensions as u32) * max_points_per_cell);

    while !active_cells.is_empty() {
        let mut next_level_cells = HashSet::new();
        let child_level = current_level + 1;
        let side_length = morton::get_side_length(radius, child_level);

        // Number of sources in each occupied cell of the child level.
        let mut level_source_counts: HashMap<u64, usize> = HashMap::new();
        if neighbourhood_limit.is_some() {
            for i in 0..points.nrows() {
                let anchor =
                    morton::point_to_anchor(points.row(i), child_level, &displacement, side_length);
                *level_source_counts
                    .entry(morton::encode_morton_point(anchor, &dimensions))
                    .or_insert(0) += 1;
            }
        }

        while let Some(cell) = active_cells.pop_front() {
            let mut cell_children = HashSet::new();

            if let Some(cell_points) = cells_point_indices.get(&cell).cloned() {
                for &i in cell_points.iter() {
                    let point = points.row(i);
                    let anchor =
                        morton::point_to_anchor(point, child_level, &displacement, side_length);
                    let key = morton::encode_morton_point(anchor, &dimensions);
                    cell_children.insert(key);
                    cells_point_indices
                        .entry(key)
                        .or_insert_with(Vec::new)
                        .push(i);
                }
            }

            let active_children: Vec<u64> = match store_empty_leaves {
                true => {
                    let all_children = morton::get_children(cell, &dimensions);
                    all_children
                }
                false => {
                    // Sort so parents sum their children in a fixed order.
                    let mut children: Vec<u64> = cell_children.iter().copied().collect();
                    children.sort_unstable();
                    children
                }
            };

            for &child in &active_children {
                all_nodes.insert(child);
                key_to_index_map.entry(child).or_insert(all_nodes.len() - 1);

                children.entry(child).or_insert_with(Vec::new);
                level_cells_map
                    .entry(child_level)
                    .or_insert_with(Vec::new)
                    .push(child);

                let source_count = cells_point_indices.get(&child).map_or(0, Vec::len);

                let split = source_count > max_points_per_cell
                    || refinement
                        .as_ref()
                        .is_some_and(|plan| plan.should_split(child))
                    || neighbourhood_limit.is_some_and(|limit| {
                        let neighbours = morton::get_neighbours(child, &dimensions);
                        let sources: usize = neighbours
                            .iter()
                            .map(|key| level_source_counts.get(key).copied().unwrap_or(0))
                            .sum();
                        source_count + sources > limit
                    });
                if split && child_level < morton_constants::MAXIMUM_LEVEL {
                    next_level_cells.insert(child);
                } else {
                    leaf_nodes.insert(child);

                    if source_count > 0 {
                        leaf_source_indices.insert(child, cells_point_indices[&child].clone());
                    }
                }
            }

            children.insert(cell, active_children.clone());
        }

        if !next_level_cells.is_empty() {
            active_cells.extend(next_level_cells);
            current_level += 1;
        }
    }

    let (u_lists, v_lists, source_key_to_index_map) = get_interaction_lists(
        &all_nodes,
        &leaf_nodes,
        &children,
        &leaf_source_indices,
        center,
        radius,
        &dimensions,
    );

    *depth = current_level + 1;

    // A cell pair within the breakpoint uses an operator when it has at least this many
    // point pairs; smaller pairs are cheaper to sum directly.
    let min_operator_pairs = 4 * interpolation_order.pow(dimensions as u32);
    let (s_lists, c_lists) = match breakpoint {
        Some(breakpoint) => get_breakpoint_lists(
            &leaf_nodes,
            &children,
            &leaf_source_indices,
            &v_lists,
            center,
            radius,
            &dimensions,
            breakpoint,
            min_operator_pairs,
        ),
        None => (HashMap::new(), HashMap::new()),
    };

    TreeLists {
        tree: all_nodes,
        leaves: leaf_nodes,
        children,
        u_lists,
        v_lists,
        s_lists,
        c_lists,
        level_cells_map,
        key_to_index_map,
        source_key_to_index_map,
        leaf_source_indices,
        leaf_target_indices: HashMap::new(),
    }
}

pub fn get_interaction_lists(
    complete_tree: &HashSet<u64>,
    leaves_set: &HashSet<u64>,
    children: &HashMap<u64, Vec<u64>>,
    leaf_sources: &HashMap<u64, Vec<usize>>,
    tree_center: &[f64],
    tree_radius: f64,
    dimensions: &Dimensions,
) -> (
    HashMap<u64, Vec<u64>>,
    HashMap<u64, Vec<u64>>,
    HashMap<u64, usize>,
) {
    // Definitions
    // -----------

    // colleagues
    // ----------
    // - For any cell, B, its colleagues are defined as the adjacent cells that are in the same tree level.

    // u_list
    // ------
    // - Only defined for leaf cells.
    // - For a leaf cell, B, the u_list of B contains the source leaf cells whose source points must be evaluated
    //   directly at B's target points.
    // - The u_list for a cell contains:
    //   - B itself, if it contains sources.
    //   - Source leaf cells adjacent to B.
    //   - All source leaf descendants of B's same-level colleagues, including descendants that are not adjacent to B.
    //   - Coarser source leaf cells adjacent to any ancestor of B. These cells are inherited from the ancestor's direct list.
    // - A cell is defined as 'adjacent' to B if they share a vertex, edge or face.
    // - Compute the interaction of U's source points with B's target points, including those handled by the X and W lists
    //   in the traditional adaptive FMM scheme. Testing proved this to be significantly more efficient than P2L and M2P.

    // v_list
    // ------
    // - The v_list of a cell, B (leaf OR non leaf), consists of those children of the colleagues of B's
    // parent cell, P(B), which are not adjacent to B.
    // - Compute the interaction from V to B using M2L translation, since two boxes are well-separated.

    // ┌───────────────────────────────────────┐───────────────────┐───────────────────┐───────────────────┐───────────────────┐
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |                                       |         V         |         V         |         V         |         V         |
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |                   U                   |───────────────────|───────────────────|───────────────────|───────────────────|
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |                                       |         U         |         U         |         V         |         V         |
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |                                       |                   |                   |                   |                   |
    // |───────────────────┐───────────────────│───────────────────│───────────────────│───────────────────────────────────────│
    // |                   |                   │                   │                   │                                       |
    // |                   |                   │                   │                   │                                       |
    // |        V          |          U        │         B         │         U         │                                       |
    // |                   |                   │                   │                   │                                       |
    // |                   |                   │                   │                   │                                       |
    // |                   |                   │                   │                   │                                       |
    // |───────────────────|───────────────────│─────────┐────┐────┐────┐────┐─────────┐                   U                   |
    // |                   |                   │         │ U  │ U  │ U  │ U  │         │                                       |
    // |                   |                   │    U    │────│────│────│────│    U    │                                       |
    // |                   |                   │         │ U  │ U  │ U  │ U  │         │                                       |
    // |        V          |         U         │─────────│────┘────┘────┘────│─────────│                                       |
    // |                   |                   │         │         │         │         │                                       |
    // |                   |                   │    U    │    U    │    U    │    U    │                                       |
    // |                   |                   │         │         │         │         │                                       |
    // │───────────────────|───────────────────│─────────└─────────│─────────└─────────│───────────────────────────────────────│
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // |         V         |         V         |         V         |         V         |                                       |
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // |───────────────────|───────────────────|───────────────────|───────────────────|                  U                    |
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // |        V          |          V        |        V          |          V        |                                       |
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // |                   |                   |                   |                   |                                       |
    // └───────────────────└───────────────────┘───────────────────└───────────────────┘───────────────────────────────────────┘

    let source_cells: HashSet<u64> = leaf_sources
        .iter()
        .filter(|(_, indices)| !indices.is_empty())
        .flat_map(|(key, _)| morton::get_ancestors(*key, dimensions))
        .collect();

    let lists: Vec<_> =
        complete_tree
            .par_iter()
            .map(|&key| {
                let mut direct = HashSet::new();
                let mut far = HashSet::new();

                if let Some(parent) = morton::get_parent(key, dimensions) {
                    for peer in morton::get_neighbours(parent, dimensions) {
                        if let Some(peer_children) = children.get(&peer) {
                            for &source in peer_children {
                                if source_cells.contains(&source)
                                    && !morton::are_adjacent(
                                        key,
                                        source,
                                        &tree_center,
                                        tree_radius,
                                        dimensions,
                                    )
                                {
                                    far.insert(source);
                                }
                            }
                        }
                    }
                }
                let mut colleagues = morton::get_neighbours(key, dimensions);
                colleagues.push(key);

                if leaves_set.contains(&key) {
                    let mut pending: Vec<u64> = colleagues
                        .into_iter()
                        .filter(|source| source_cells.contains(source))
                        .collect();

                    while let Some(source) = pending.pop() {
                        if leaves_set.contains(&source) {
                            direct.insert(source);
                        } else if let Some(source_children) = children.get(&source) {
                            pending.extend(
                                source_children
                                    .iter()
                                    .copied()
                                    .filter(|child| source_cells.contains(child)),
                            );
                        }
                    }
                } else {
                    direct.extend(colleagues.into_iter().filter(|source| {
                        leaves_set.contains(source) && source_cells.contains(source)
                    }));
                }
                (key, direct, far)
            })
            .collect();

    let mut leaf_directs = Vec::with_capacity(leaves_set.len());
    let mut inherited_directs = HashMap::new();
    let mut v_lists = HashMap::new();

    for (key, direct, far) in lists {
        if leaves_set.contains(&key) {
            leaf_directs.push((key, direct));
        } else if !direct.is_empty() {
            inherited_directs.insert(key, direct);
        }
        if !far.is_empty() {
            v_lists.insert(key, sorted_keys(&far));
        }
    }

    let u_lists = leaf_directs
        .into_par_iter()
        .filter_map(|(leaf, mut direct)| {
            let mut ancestor = morton::get_parent(leaf, dimensions);

            while let Some(key) = ancestor {
                if let Some(inhereted) = inherited_directs.get(&key) {
                    direct.extend(inhereted.iter().copied());
                }
                ancestor = morton::get_parent(key, dimensions);
            }
            if direct.is_empty() {
                None
            } else {
                Some((leaf, sorted_keys(&direct)))
            }
        })
        .collect();

    let mut source_cells: Vec<u64> = source_cells.iter().cloned().collect();
    source_cells.sort_unstable();

    let source_key_to_index_map = source_cells
        .into_iter()
        .enumerate()
        .map(|(idx, key)| (key, idx))
        .collect();

    (u_lists, v_lists, source_key_to_index_map)
}

/// Where the point pairs of two cells lie relative to the breakpoint of a piecewise kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BreakpointSide {
    /// Every point pair is closer than the breakpoint.
    Within,
    /// Point pairs may lie on both sides of the breakpoint.
    Cut,
    /// Every point pair is further apart than the breakpoint.
    Beyond,
}

/// Relative margin on the squared breakpoint, so that rounding never classes a cut pair
/// as within or beyond.
const BREAKPOINT_MARGIN: f64 = 1e-9;

/// Classifies two cells from the distance between their centres along each axis and
/// `reach`, half the sum of their side lengths.
pub(crate) fn breakpoint_side(
    separations: impl Iterator<Item = f64>,
    reach: f64,
    breakpoint: f64,
) -> BreakpointSide {
    let (mut nearest, mut furthest) = (0.0, 0.0);
    for separation in separations {
        let low = (separation.abs() - reach).max(0.0);
        let high = separation.abs() + reach;
        nearest += low * low;
        furthest += high * high;
    }
    let limit = breakpoint * breakpoint;
    if furthest <= limit * (1.0 - BREAKPOINT_MARGIN) {
        BreakpointSide::Within
    } else if nearest >= limit * (1.0 + BREAKPOINT_MARGIN) {
        BreakpointSide::Beyond
    } else {
        BreakpointSide::Cut
    }
}

/// Classifies two cells of side `length` whose centres are `vector` cells apart: a v_list
/// pair. The M2L precomputation classifies its operators with the same function.
pub(crate) fn breakpoint_side_of_vector(
    vector: &[i32],
    length: f64,
    breakpoint: f64,
) -> BreakpointSide {
    breakpoint_side(
        vector.iter().map(|&component| component as f64 * length),
        length,
        breakpoint,
    )
}

/// Builds the two lists that add the correction of a piecewise kernel, for the v_list
/// pairs that the kernel's breakpoint cuts.
///
/// The M2L operator of such a pair approximates the kernel's outer formula only, so the
/// correction is still owed for every point pair within the breakpoint. Each cut pair is
/// followed down the tree, and for a pair of descendants:
///
/// - beyond the breakpoint, the correction is zero and nothing is added;
/// - within the breakpoint, the correction is smooth: the pair goes in the c_list of
///   the target cell, to be translated with an operator of the correction, unless it
///   has fewer than `min_operator_pairs` point pairs, when its leaves go in s_lists;
/// - still cut and both leaves, the pair goes in the s_list of the target leaf, to be
///   summed directly.
///
/// Returns `(s_lists, c_lists)`, each sorted by Morton code.
pub fn get_breakpoint_lists(
    leaves_set: &HashSet<u64>,
    children: &HashMap<u64, Vec<u64>>,
    leaf_sources: &HashMap<u64, Vec<usize>>,
    v_lists: &HashMap<u64, Vec<u64>>,
    tree_center: &[f64],
    tree_radius: f64,
    dimensions: &Dimensions,
    breakpoint: f64,
    min_operator_pairs: usize,
) -> (HashMap<u64, Vec<u64>>, HashMap<u64, Vec<u64>>) {
    // Number of sources in every cell that has any.
    let mut source_counts: HashMap<u64, usize> = HashMap::new();
    for (&leaf, indices) in leaf_sources
        .iter()
        .filter(|(_, indices)| !indices.is_empty())
    {
        let mut ancestor = Some(leaf);
        while let Some(key) = ancestor {
            *source_counts.entry(key).or_insert(0) += indices.len();
            ancestor = morton::get_parent(key, dimensions);
        }
    }

    let pairs = BreakpointPairs {
        leaves_set,
        children,
        source_counts: &source_counts,
        tree_center,
        tree_radius,
        dimensions,
        breakpoint,
        min_operator_pairs,
    };

    let found: Vec<(Vec<(u64, u64)>, Vec<(u64, u64)>)> = v_lists
        .par_iter()
        .map(|(&target, v_list)| {
            let (mut direct, mut far) = (Vec::new(), Vec::new());
            let (center, length) =
                morton::get_center_length(target, tree_center, tree_radius, dimensions);
            for &source in v_list {
                let (source_center, _) =
                    morton::get_center_length(source, tree_center, tree_radius, dimensions);
                let vector: Vec<i32> = center
                    .iter()
                    .zip(source_center.iter())
                    .map(|(c, v)| ((c - v) / length).round() as i32)
                    .collect();
                if breakpoint_side_of_vector(&vector, length, breakpoint) == BreakpointSide::Cut {
                    pairs.split(target, source, &mut direct, &mut far);
                }
            }
            (direct, far)
        })
        .collect();

    let (mut s_lists, mut c_lists) = (HashMap::new(), HashMap::new());
    for (direct, far) in found {
        for (target, source) in direct {
            s_lists.entry(target).or_insert_with(Vec::new).push(source);
        }
        for (target, source) in far {
            c_lists.entry(target).or_insert_with(Vec::new).push(source);
        }
    }
    s_lists.values_mut().for_each(|list| list.sort_unstable());
    c_lists.values_mut().for_each(|list| list.sort_unstable());

    (s_lists, c_lists)
}

/// The tree, as [`get_breakpoint_lists`] follows cut pairs down it.
struct BreakpointPairs<'a> {
    leaves_set: &'a HashSet<u64>,
    children: &'a HashMap<u64, Vec<u64>>,
    source_counts: &'a HashMap<u64, usize>,
    tree_center: &'a [f64],
    tree_radius: f64,
    dimensions: &'a Dimensions,
    breakpoint: f64,
    min_operator_pairs: usize,
}

impl BreakpointPairs<'_> {
    /// Classifies a target cell and a source cell, which may be on different levels.
    fn side(&self, target: u64, source: u64) -> BreakpointSide {
        let (center, length) =
            morton::get_center_length(target, self.tree_center, self.tree_radius, self.dimensions);
        let (source_center, source_length) =
            morton::get_center_length(source, self.tree_center, self.tree_radius, self.dimensions);
        breakpoint_side(
            center.iter().zip(source_center.iter()).map(|(c, v)| c - v),
            0.5 * (length + source_length),
            self.breakpoint,
        )
    }

    /// Children of a cell: all of them for a target cell, those with sources for a
    /// source cell.
    fn children(&self, key: u64, with_sources: bool) -> Vec<u64> {
        self.children.get(&key).map_or(Vec::new(), |children| {
            children
                .iter()
                .copied()
                .filter(|child| !with_sources || self.source_counts.contains_key(child))
                .collect()
        })
    }

    fn leaves_below(&self, key: u64, with_sources: bool, leaves: &mut Vec<u64>) {
        if self.leaves_set.contains(&key) {
            leaves.push(key);
        } else {
            for child in self.children(key, with_sources) {
                self.leaves_below(child, with_sources, leaves);
            }
        }
    }

    /// Number of point pairs of two cells, with source counts standing in for targets.
    fn point_pairs(&self, target: u64, source: u64) -> usize {
        let count = |key: u64| self.source_counts.get(&key).copied().unwrap_or(0).max(1);
        count(target) * count(source)
    }

    /// Adds the correction for a target cell and a source cell.
    fn descend(
        &self,
        target: u64,
        source: u64,
        direct: &mut Vec<(u64, u64)>,
        far: &mut Vec<(u64, u64)>,
    ) {
        match self.side(target, source) {
            BreakpointSide::Beyond => {}
            BreakpointSide::Within => {
                if self.point_pairs(target, source) >= self.min_operator_pairs {
                    far.push((target, source));
                } else {
                    let (mut targets, mut sources) = (Vec::new(), Vec::new());
                    self.leaves_below(target, false, &mut targets);
                    self.leaves_below(source, true, &mut sources);
                    for &target in &targets {
                        direct.extend(sources.iter().map(|&source| (target, source)));
                    }
                }
            }
            BreakpointSide::Cut => self.split(target, source, direct, far),
        }
    }

    /// Adds the correction for a pair that the breakpoint cuts: directly for two leaves,
    /// otherwise through the children of each cell that has them.
    fn split(
        &self,
        target: u64,
        source: u64,
        direct: &mut Vec<(u64, u64)>,
        far: &mut Vec<(u64, u64)>,
    ) {
        let targets = match self.leaves_set.contains(&target) {
            true => vec![target],
            false => self.children(target, false),
        };
        let sources = match self.leaves_set.contains(&source) {
            true => vec![source],
            false => self.children(source, true),
        };
        if targets == [target] && sources == [source] {
            direct.push((target, source));
            return;
        }
        for &target in &targets {
            for &source in &sources {
                self.descend(target, source, direct, far);
            }
        }
    }
}

/// Returns the keys in ascending order, so FMM passes sum interactions in the same order on
/// every run instead of in the randomised order of a `HashSet`.
fn sorted_keys(keys: &HashSet<u64>) -> Vec<u64> {
    let mut sorted: Vec<u64> = keys.iter().copied().collect();
    sorted.sort_unstable();
    sorted
}

pub fn points_to_keys(
    points: MatRef<f64>,
    leaves_set: &HashSet<u64>,
    depth: u64,
    center: &[f64],
    radius: f64,
    dimensions: &Dimensions,
) -> Result<Vec<u64>, FmmError> {
    let side_length = morton::get_side_length(radius, depth);
    let displacement: Vec<f64> = center.iter().map(|&c| c - radius).collect();

    points
        .par_row_iter()
        .enumerate()
        .map(|(idx, point)| {
            let anchor = morton::point_to_anchor(point, depth, &displacement, side_length);
            let mut current_key = morton::encode_morton_point(anchor, &dimensions);

            while !leaves_set.contains(&current_key) {
                current_key = morton::get_parent(current_key, &dimensions)
                    .ok_or(FmmError::PointOutsideTree { point_index: idx })?;
            }

            Ok(current_key)
        })
        .collect()
}

pub fn get_points_to_leaves_map(point_keys: &Vec<u64>) -> HashMap<u64, Vec<usize>> {
    let mut indices_map: HashMap<u64, Vec<usize>> = HashMap::new();

    for (i, &value) in point_keys.iter().enumerate() {
        indices_map.entry(value).or_default().push(i);
    }

    indices_map.iter_mut().for_each(|(_k, v)| {
        v.sort();
    });

    indices_map
}
