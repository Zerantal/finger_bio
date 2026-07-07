use std::collections::VecDeque;
use std::f64::consts::PI;

use super::skeleton::{neighbor_indexes, pixel_step_length, skeleton_degrees};
use super::topology::{topology_boundary_distance, topology_contact_support};
use super::{
    RidgeTopologyEvent, RidgeTopologyKind, TopologyJunctionRejection,
    TopologyJunctionRejectionReason, directional_angle_error, wrap_angle,
};

#[derive(Clone, Copy)]
pub(in crate::features) struct SkeletonBranch {
    pub(in crate::features) direction: f64,
    pub(in crate::features) length: f64,
    pub(in crate::features) reaches_edge: bool,
    pub(in crate::features) fit_residual: f64,
}

struct ValidClusterAnchor {
    anchor: usize,
    branch_directions: Vec<f64>,
    topology_support: f64,
    score: f64,
}

#[derive(Clone, Copy)]
enum BranchDirectionMode {
    FittedCourse,
    LegacySampleRay,
}

pub(in crate::features) fn topology_bifurcation_events(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> Vec<RidgeTopologyEvent> {
    topology_cluster_bifurcation_events(
        skeleton,
        ridge_confidence,
        ridge_confidence,
        width,
        height,
        allow_edge_branches,
    )
}

pub(in crate::features) fn topology_bifurcation_analysis(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> (Vec<RidgeTopologyEvent>, Vec<TopologyJunctionRejection>) {
    let events = topology_cluster_bifurcation_events(
        skeleton,
        ridge_confidence,
        contact_confidence,
        width,
        height,
        allow_edge_branches,
    );
    let rejections =
        topology_local_junction_rejections(skeleton, contact_confidence, width, height);
    (events, rejections)
}

fn topology_cluster_bifurcation_events(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> Vec<RidgeTopologyEvent> {
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BRANCH_LENGTH: f64 = 3.0;
    const MIN_BOUNDARY_DISTANCE: f64 = 6.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.65;
    let degrees = skeleton_degrees(skeleton, width, height);
    let mut visited = vec![false; skeleton.len()];
    let mut events = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if visited[index] || !is_bifurcation_seed(skeleton, &degrees, width, height, x, y) {
                continue;
            }
            let cluster =
                collect_junction_cluster(skeleton, &degrees, &mut visited, width, height, index);
            let Some((anchor, branch_directions, topology_support)) = best_valid_cluster_anchor(
                skeleton,
                ridge_confidence,
                width,
                height,
                &cluster,
                allow_edge_branches,
                MIN_BRANCH_LENGTH,
                MIN_TOPOLOGY_SUPPORT,
            ) else {
                continue;
            };
            let boundary_distance = topology_boundary_distance(
                contact_confidence,
                width,
                height,
                anchor % width,
                anchor / width,
                10,
            );
            let contact_support = topology_contact_support(
                contact_confidence,
                width,
                height,
                anchor % width,
                anchor / width,
                4,
            );
            if boundary_distance < MIN_BOUNDARY_DISTANCE
                || contact_confidence[anchor] < MIN_FOREGROUND_CONFIDENCE
                || contact_support < MIN_CONTACT_SUPPORT
            {
                continue;
            }
            events.push(RidgeTopologyEvent {
                kind: RidgeTopologyKind::Bifurcation,
                x: (anchor % width) as f64,
                y: (anchor / width) as f64,
                other_x: None,
                other_y: None,
                confidence: topology_support,
                boundary_distance,
                directions: branch_directions,
                gap_length: None,
            });
        }
    }
    events
}

fn topology_local_junction_rejections(
    skeleton: &[bool],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
) -> Vec<TopologyJunctionRejection> {
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BRANCH_LENGTH: f64 = 3.0;
    const MIN_BOUNDARY_DISTANCE: f64 = 6.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.65;
    let degrees = skeleton_degrees(skeleton, width, height);
    let mut rejections = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let seed = y * width + x;
            if !skeleton[seed] || degrees[seed] < 3 {
                continue;
            }
            let local_junction =
                collect_local_junction_neighborhood(skeleton, &degrees, width, height, seed, 2.0);
            let mut branches =
                trace_cluster_branches(skeleton, width, height, &local_junction, seed);
            deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
            let sustained_branches = branches
                .iter()
                .copied()
                .filter(|branch| branch.length >= MIN_BRANCH_LENGTH)
                .collect::<Vec<_>>();
            let boundary_distance =
                topology_boundary_distance(contact_confidence, width, height, x, y, 10);
            if sustained_branches.len() < 3 {
                continue;
            }
            let topology_support = branch_topology_support(&sustained_branches);
            let foreground_confidence = contact_confidence[seed];
            let contact_support =
                topology_contact_support(contact_confidence, width, height, x, y, 4);
            let reason = if topology_bifurcation_signature(&sustained_branches).is_none() {
                TopologyJunctionRejectionReason::InvalidBranchGeometry
            } else if boundary_distance < MIN_BOUNDARY_DISTANCE
                || foreground_confidence < MIN_FOREGROUND_CONFIDENCE
                || contact_support < MIN_CONTACT_SUPPORT
            {
                TopologyJunctionRejectionReason::NearBoundary
            } else if topology_support < MIN_TOPOLOGY_SUPPORT {
                TopologyJunctionRejectionReason::LowConfidence
            } else {
                continue;
            };
            rejections.push(topology_junction_rejection_from_branches(
                reason,
                seed,
                seed,
                width,
                topology_support,
                foreground_confidence,
                boundary_distance,
                &branches,
                &sustained_branches,
            ));
        }
    }
    suppress_nearby_topology_rejections(rejections, 3.0)
}

fn branch_topology_support(sustained_branches: &[SkeletonBranch]) -> f64 {
    const DIRECTION_FIT_LENGTH: f64 = 10.0;
    let mut lengths = sustained_branches
        .iter()
        .map(|branch| branch.length.min(DIRECTION_FIT_LENGTH) / DIRECTION_FIT_LENGTH)
        .collect::<Vec<_>>();
    lengths.sort_by(|left, right| right.total_cmp(left));
    lengths.iter().take(3).sum::<f64>() / 3.0
}

fn cluster_anchor_score(sustained_branches: &[SkeletonBranch], topology_support: f64) -> f64 {
    let mut residuals = sustained_branches
        .iter()
        .map(|branch| branch.fit_residual)
        .collect::<Vec<_>>();
    residuals.sort_by(|left, right| left.total_cmp(right));
    let residual = residuals.iter().take(3).sum::<f64>() / 3.0;
    residual - 0.25 * topology_support
}

fn collect_local_junction_neighborhood(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
    seed: usize,
    radius: f64,
) -> Vec<usize> {
    let seed_x = (seed % width) as f64;
    let seed_y = (seed / width) as f64;
    let mut visited = vec![false; skeleton.len()];
    let mut queue = VecDeque::from([seed]);
    let mut cluster = Vec::new();
    visited[seed] = true;
    while let Some(index) = queue.pop_front() {
        cluster.push(index);
        let x = index % width;
        let y = index / width;
        for neighbor in neighbor_indexes(width, height, x, y) {
            if visited[neighbor] || !skeleton[neighbor] || degrees[neighbor] < 2 {
                continue;
            }
            let dx = (neighbor % width) as f64 - seed_x;
            let dy = (neighbor / width) as f64 - seed_y;
            if dx.hypot(dy) > radius {
                continue;
            }
            visited[neighbor] = true;
            queue.push_back(neighbor);
        }
    }
    cluster
}

fn topology_junction_rejection_from_branches(
    reason: TopologyJunctionRejectionReason,
    seed: usize,
    anchor: usize,
    width: usize,
    confidence: f64,
    foreground_confidence: f64,
    boundary_distance: f64,
    branches: &[SkeletonBranch],
    sustained_branches: &[SkeletonBranch],
) -> TopologyJunctionRejection {
    TopologyJunctionRejection {
        reason,
        seed_x: (seed % width) as f64,
        seed_y: (seed / width) as f64,
        x: (anchor % width) as f64,
        y: (anchor / width) as f64,
        confidence,
        foreground_confidence,
        boundary_distance,
        raw_branch_count: branches.len(),
        sustained_branch_count: sustained_branches.len(),
        raw_branch_lengths: branches.iter().map(|branch| branch.length).collect(),
        sustained_branch_lengths: sustained_branches
            .iter()
            .map(|branch| branch.length)
            .collect(),
        raw_branch_directions: branches.iter().map(|branch| branch.direction).collect(),
        sustained_branch_directions: sustained_branches
            .iter()
            .map(|branch| branch.direction)
            .collect(),
    }
}

fn suppress_nearby_topology_rejections(
    mut rejections: Vec<TopologyJunctionRejection>,
    radius: f64,
) -> Vec<TopologyJunctionRejection> {
    rejections.sort_by(|left, right| {
        right
            .sustained_branch_count
            .cmp(&left.sustained_branch_count)
            .then_with(|| right.raw_branch_count.cmp(&left.raw_branch_count))
            .then_with(|| right.confidence.total_cmp(&left.confidence))
            .then_with(|| {
                rejection_branch_length_sum(right).total_cmp(&rejection_branch_length_sum(left))
            })
    });
    let mut retained: Vec<TopologyJunctionRejection> = Vec::new();
    for rejection in rejections {
        if retained.iter().any(|other| {
            (other.seed_x - rejection.seed_x).hypot(other.seed_y - rejection.seed_y) <= radius
        }) {
            continue;
        }
        retained.push(rejection);
    }
    retained.sort_by(|left, right| {
        left.seed_y
            .total_cmp(&right.seed_y)
            .then_with(|| left.seed_x.total_cmp(&right.seed_x))
    });
    retained
}

fn rejection_branch_length_sum(rejection: &TopologyJunctionRejection) -> f64 {
    rejection.sustained_branch_lengths.iter().sum()
}

pub(in crate::features) fn topology_bifurcation_signature(
    branches: &[SkeletonBranch],
) -> Option<Vec<f64>> {
    if branches.len() < 3 {
        return None;
    }
    // A fingerprint bifurcation is commonly asymmetric: one child continues
    // the trunk while the other peels away. Requiring both children to turn
    // substantially rejects precisely that common shape.
    const MIN_DIVERGING_DEFLECTION: f64 = 12.0_f64.to_radians();
    const MAX_CHILD_DEFLECTION: f64 = 110.0_f64.to_radians();
    const MIN_SPLIT_ANGLE: f64 = 12.0_f64.to_radians();
    const MAX_SPLIT_ANGLE: f64 = 140.0_f64.to_radians();
    let mut best = None;
    let mut best_score = f64::INFINITY;
    for trunk in 0..branches.len() {
        for first_child in 0..branches.len() {
            if first_child == trunk {
                continue;
            }
            for second_child in first_child + 1..branches.len() {
                if second_child == trunk {
                    continue;
                }
                let opposite = wrap_angle(branches[trunk].direction + PI);
                let first_deflection =
                    directional_angle_error(opposite, branches[first_child].direction);
                let second_deflection =
                    directional_angle_error(opposite, branches[second_child].direction);
                let split = directional_angle_error(
                    branches[first_child].direction,
                    branches[second_child].direction,
                );
                if first_deflection.max(second_deflection) < MIN_DIVERGING_DEFLECTION
                    || first_deflection > MAX_CHILD_DEFLECTION
                    || second_deflection > MAX_CHILD_DEFLECTION
                    || !(MIN_SPLIT_ANGLE..=MAX_SPLIT_ANGLE).contains(&split)
                {
                    continue;
                }
                // Prefer a clear trunk continuation plus a sustained diverging
                // child, without requiring the split to be symmetric.
                let score = first_deflection.min(second_deflection)
                    + 0.25 * first_deflection.max(second_deflection);
                if score < best_score {
                    best_score = score;
                    best = Some(vec![
                        branches[trunk].direction,
                        branches[first_child].direction,
                        branches[second_child].direction,
                    ]);
                }
            }
        }
    }
    best
}

pub(in crate::features) fn deduplicate_branch_directions(
    branches: &mut Vec<SkeletonBranch>,
    tolerance: f64,
) {
    let mut unique: Vec<SkeletonBranch> = Vec::new();
    for branch in branches.drain(..) {
        if let Some(existing) = unique.iter_mut().find(|existing| {
            directional_angle_error(existing.direction, branch.direction) <= tolerance
        }) {
            if branch.length > existing.length {
                *existing = branch;
            }
        } else {
            unique.push(branch);
        }
    }
    *branches = unique;
}

fn is_bifurcation_seed(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> bool {
    let index = y * width + x;
    if !skeleton[index] {
        return false;
    }
    if degrees[index] >= 3 {
        return true;
    }
    if degrees[index] != 2 {
        return false;
    }
    neighbor_indexes(width, height, x, y)
        .into_iter()
        .any(|neighbor| skeleton[neighbor] && degrees[neighbor] >= 3)
}

fn collect_junction_cluster(
    skeleton: &[bool],
    degrees: &[usize],
    visited: &mut [bool],
    width: usize,
    height: usize,
    seed: usize,
) -> Vec<usize> {
    let mut queue = VecDeque::from([seed]);
    let mut cluster = Vec::new();
    visited[seed] = true;
    while let Some(index) = queue.pop_front() {
        cluster.push(index);
        let x = index % width;
        let y = index / width;
        for neighbor in neighbor_indexes(width, height, x, y) {
            if visited[neighbor] || !skeleton[neighbor] {
                continue;
            }
            if degrees[neighbor] < 2 {
                continue;
            }
            if degrees[neighbor] >= 3
                || (degrees[neighbor] == 2
                    && neighbor_indexes(width, height, neighbor % width, neighbor / width)
                        .into_iter()
                        .any(|adjacent| skeleton[adjacent] && degrees[adjacent] >= 3))
            {
                visited[neighbor] = true;
                queue.push_back(neighbor);
            }
        }
    }
    cluster
}

fn best_valid_cluster_anchor(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
    cluster: &[usize],
    allow_edge_branches: bool,
    min_branch_length: f64,
    min_topology_support: f64,
) -> Option<(usize, Vec<f64>, f64)> {
    let extended = cluster_is_extended(cluster, width);
    let mut best = None;
    for anchor in cluster_anchor_candidates(cluster, ridge_confidence, width, false) {
        let boundary_distance = topology_boundary_distance(
            ridge_confidence,
            width,
            height,
            anchor % width,
            anchor / width,
            10,
        );
        if extended && boundary_distance < 2.0 {
            continue;
        }
        if let Some(candidate) = valid_cluster_anchor(
            skeleton,
            width,
            height,
            cluster,
            anchor,
            allow_edge_branches,
            min_branch_length,
            min_topology_support,
        ) {
            if best
                .as_ref()
                .is_none_or(|current: &ValidClusterAnchor| candidate.score < current.score)
            {
                best = Some(candidate);
            }
        }
    }
    if best.is_none() && extended {
        for anchor in cluster_anchor_candidates(cluster, ridge_confidence, width, true) {
            if let Some(candidate) = valid_cluster_anchor(
                skeleton,
                width,
                height,
                cluster,
                anchor,
                allow_edge_branches,
                min_branch_length,
                min_topology_support,
            ) {
                if best
                    .as_ref()
                    .is_none_or(|current: &ValidClusterAnchor| candidate.score < current.score)
                {
                    best = Some(candidate);
                }
            }
        }
    }
    best.map(|candidate| {
        (
            candidate.anchor,
            candidate.branch_directions,
            candidate.topology_support,
        )
    })
}

fn valid_cluster_anchor(
    skeleton: &[bool],
    width: usize,
    height: usize,
    cluster: &[usize],
    anchor: usize,
    allow_edge_branches: bool,
    min_branch_length: f64,
    min_topology_support: f64,
) -> Option<ValidClusterAnchor> {
    let branches = trace_cluster_branches_with_mode(
        skeleton,
        width,
        height,
        cluster,
        anchor,
        BranchDirectionMode::FittedCourse,
    );
    if let Some(candidate) = valid_anchor_from_branches(
        anchor,
        branches,
        allow_edge_branches,
        min_branch_length,
        min_topology_support,
        0.0,
    ) {
        return Some(candidate);
    }
    let branches = trace_cluster_branches_with_mode(
        skeleton,
        width,
        height,
        cluster,
        anchor,
        BranchDirectionMode::LegacySampleRay,
    );
    valid_anchor_from_branches(
        anchor,
        branches,
        allow_edge_branches,
        min_branch_length,
        min_topology_support,
        0.5,
    )
}

fn valid_anchor_from_branches(
    anchor: usize,
    mut branches: Vec<SkeletonBranch>,
    allow_edge_branches: bool,
    min_branch_length: f64,
    min_topology_support: f64,
    score_penalty: f64,
) -> Option<ValidClusterAnchor> {
    deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
    let sustained_branches = branches
        .iter()
        .copied()
        .filter(|branch| {
            branch.length >= min_branch_length || (allow_edge_branches && branch.reaches_edge)
        })
        .collect::<Vec<_>>();
    if sustained_branches.len() < 3 {
        return None;
    }
    let branch_directions = topology_bifurcation_signature(&sustained_branches)?;
    let topology_support = branch_topology_support(&sustained_branches);
    (topology_support >= min_topology_support).then(|| ValidClusterAnchor {
        anchor,
        branch_directions,
        topology_support,
        score: cluster_anchor_score(&sustained_branches, topology_support) + score_penalty,
    })
}

fn cluster_anchor_candidates(
    cluster: &[usize],
    ridge_confidence: &[f64],
    width: usize,
    confidence_first: bool,
) -> Vec<usize> {
    let center_x = cluster
        .iter()
        .map(|index| (index % width) as f64)
        .sum::<f64>()
        / cluster.len() as f64;
    let center_y = cluster
        .iter()
        .map(|index| (index / width) as f64)
        .sum::<f64>()
        / cluster.len() as f64;
    let mut candidates = cluster.to_vec();
    if confidence_first {
        candidates.sort_by(|left, right| {
            ridge_confidence[*right]
                .total_cmp(&ridge_confidence[*left])
                .then_with(|| {
                    let left_dx = (*left % width) as f64 - center_x;
                    let left_dy = (*left / width) as f64 - center_y;
                    let right_dx = (*right % width) as f64 - center_x;
                    let right_dy = (*right / width) as f64 - center_y;
                    left_dx.hypot(left_dy).total_cmp(&right_dx.hypot(right_dy))
                })
        });
    } else {
        candidates.sort_by(|left, right| {
            let left_dx = (*left % width) as f64 - center_x;
            let left_dy = (*left / width) as f64 - center_y;
            let right_dx = (*right % width) as f64 - center_x;
            let right_dy = (*right / width) as f64 - center_y;
            left_dx
                .hypot(left_dy)
                .total_cmp(&right_dx.hypot(right_dy))
                .then_with(|| ridge_confidence[*right].total_cmp(&ridge_confidence[*left]))
        });
    }
    candidates
}

fn cluster_is_extended(cluster: &[usize], width: usize) -> bool {
    let min_x = cluster.iter().map(|index| index % width).min().unwrap_or(0);
    let max_x = cluster.iter().map(|index| index % width).max().unwrap_or(0);
    let min_y = cluster.iter().map(|index| index / width).min().unwrap_or(0);
    let max_y = cluster.iter().map(|index| index / width).max().unwrap_or(0);
    let span_x = max_x.saturating_sub(min_x);
    let span_y = max_y.saturating_sub(min_y);
    cluster.len() >= 24 || span_x.max(span_y) >= 18
}

fn trace_cluster_branches(
    skeleton: &[bool],
    width: usize,
    height: usize,
    cluster: &[usize],
    anchor: usize,
) -> Vec<SkeletonBranch> {
    trace_cluster_branches_with_mode(
        skeleton,
        width,
        height,
        cluster,
        anchor,
        BranchDirectionMode::FittedCourse,
    )
}

fn trace_cluster_branches_with_mode(
    skeleton: &[bool],
    width: usize,
    height: usize,
    cluster: &[usize],
    anchor: usize,
    direction_mode: BranchDirectionMode,
) -> Vec<SkeletonBranch> {
    let mut in_cluster = vec![false; skeleton.len()];
    for index in cluster {
        in_cluster[*index] = true;
    }
    let mut seen_starts = vec![false; skeleton.len()];
    let mut branches = Vec::new();
    for index in cluster {
        let x = index % width;
        let y = index / width;
        for neighbor in neighbor_indexes(width, height, x, y) {
            if !skeleton[neighbor] || in_cluster[neighbor] || seen_starts[neighbor] {
                continue;
            }
            seen_starts[neighbor] = true;
            if let Some(branch) = trace_branch_from_cluster(
                skeleton,
                width,
                height,
                &in_cluster,
                anchor,
                *index,
                neighbor,
                direction_mode,
            ) {
                branches.push(branch);
            }
        }
    }
    branches.sort_by(|left, right| right.length.total_cmp(&left.length));
    branches
}

fn trace_branch_from_cluster(
    skeleton: &[bool],
    width: usize,
    height: usize,
    in_cluster: &[bool],
    anchor: usize,
    cluster_index: usize,
    start: usize,
    direction_mode: BranchDirectionMode,
) -> Option<SkeletonBranch> {
    let anchor_x = (anchor % width) as f64;
    let anchor_y = (anchor / width) as f64;
    let mut previous = cluster_index;
    let mut current = start;
    let mut length = pixel_step_length(cluster_index, start, width);
    let mut samples = vec![start];
    let mut guard = 0;
    while guard < 64 {
        guard += 1;
        let x = current % width;
        let y = current / width;
        let next_candidates: Vec<_> = neighbor_indexes(width, height, x, y)
            .into_iter()
            .filter(|neighbor| {
                skeleton[*neighbor]
                    && *neighbor != previous
                    && !in_cluster[*neighbor]
                    && !samples.contains(neighbor)
            })
            .collect();
        if next_candidates.is_empty() {
            break;
        }
        let incoming_x = (current % width) as f64 - (previous % width) as f64;
        let incoming_y = (current / width) as f64 - (previous / width) as f64;
        let next = next_candidates.into_iter().max_by(|left, right| {
            let continuation = |candidate: usize| {
                let dx = (candidate % width) as f64 - (current % width) as f64;
                let dy = (candidate / width) as f64 - (current / width) as f64;
                (incoming_x * dx + incoming_y * dy) / (incoming_x.hypot(incoming_y) * dx.hypot(dy))
            };
            continuation(*left).total_cmp(&continuation(*right))
        })?;
        let next_dx = (next % width) as f64 - (current % width) as f64;
        let next_dy = (next / width) as f64 - (current / width) as f64;
        let continuation = (incoming_x * next_dx + incoming_y * next_dy)
            / (incoming_x.hypot(incoming_y) * next_dx.hypot(next_dy));
        if continuation < 75.0_f64.to_radians().cos() {
            break;
        }
        previous = current;
        current = next;
        length += pixel_step_length(previous, current, width);
        samples.push(current);
    }
    let (direction, fit_residual) = match direction_mode {
        BranchDirectionMode::FittedCourse => {
            fit_branch_course_direction(anchor_x, anchor_y, &samples, width)?
        }
        BranchDirectionMode::LegacySampleRay => {
            // Estimate course beyond the noisy pixels immediately surrounding
            // a thinned junction. This is the previous fallback behaviour:
            // less stable than a fitted course, but useful when the fit would
            // reject an otherwise obvious bifurcation.
            let sample = samples[samples.len().min(9).saturating_sub(1)];
            (
                ((sample / width) as f64 - anchor_y).atan2((sample % width) as f64 - anchor_x),
                1.0,
            )
        }
    };
    let current_x = current % width;
    let current_y = current / width;
    let reaches_edge =
        current_x <= 1 || current_y <= 1 || current_x + 2 >= width || current_y + 2 >= height;
    Some(SkeletonBranch {
        direction,
        length,
        reaches_edge,
        fit_residual,
    })
}

fn fit_branch_course_direction(
    anchor_x: f64,
    anchor_y: f64,
    samples: &[usize],
    width: usize,
) -> Option<(f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    let fit_start = samples.len().min(2);
    let fit_end = samples.len().min(12);
    let fit_samples = if fit_end > fit_start + 2 {
        &samples[fit_start..fit_end]
    } else {
        samples
    };
    let mean_x = fit_samples
        .iter()
        .map(|index| (*index % width) as f64)
        .sum::<f64>()
        / fit_samples.len() as f64;
    let mean_y = fit_samples
        .iter()
        .map(|index| (*index / width) as f64)
        .sum::<f64>()
        / fit_samples.len() as f64;
    let direction = if (mean_x - anchor_x).hypot(mean_y - anchor_y) > 1.0e-6 {
        (mean_y - anchor_y).atan2(mean_x - anchor_x)
    } else {
        let sample = *fit_samples.last()?;
        ((sample / width) as f64 - anchor_y).atan2((sample % width) as f64 - anchor_x)
    };
    let normal_x = -direction.sin();
    let normal_y = direction.cos();
    let residual = (fit_samples
        .iter()
        .map(|sample| {
            let dx = (*sample % width) as f64 - anchor_x;
            let dy = (*sample / width) as f64 - anchor_y;
            let distance = dx * normal_x + dy * normal_y;
            distance * distance
        })
        .sum::<f64>()
        / fit_samples.len() as f64)
        .sqrt();
    Some((direction, residual))
}
