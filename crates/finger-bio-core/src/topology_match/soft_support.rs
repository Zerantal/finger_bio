use std::f64::consts::PI;

use crate::{
    RidgeTopologyEvent, RidgeTopologyKind, SimilarityTransform, SoftTopologyEvent, SoftTopologyKind,
};

use super::{SoftTopologyMatch, SoftTopologySupport, circular_direction_error};

#[must_use]
pub fn soft_topology_transform_support(
    first: &[SoftTopologyEvent],
    second: &[SoftTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> SoftTopologySupport {
    let mut candidates = Vec::new();
    for (first_index, event) in first.iter().enumerate() {
        let (anchor_x, anchor_y) = soft_topology_anchor(event);
        let (predicted_x, predicted_y) = transform.transform_point(anchor_x, anchor_y);
        for (second_index, other) in second.iter().enumerate() {
            if event.kind != other.kind || event.directions.len() != other.directions.len() {
                continue;
            }
            let (other_x, other_y) = soft_topology_anchor(other);
            let position_error = (predicted_x - other_x).hypot(predicted_y - other_y);
            if position_error > max_position_error {
                continue;
            }
            let length_error = (event.length - other.length).abs();
            let length_tolerance = 4.0_f64.max(event.length.max(other.length) * 0.4);
            if event.kind == SoftTopologyKind::Continuation && length_error > length_tolerance {
                continue;
            }
            let direction_error =
                soft_direction_set_error(&event.directions, &other.directions, transform.angle);
            let geometry_limit = match event.kind {
                SoftTopologyKind::Continuation => 30.0_f64.to_radians(),
                SoftTopologyKind::Junction => 40.0_f64.to_radians(),
                SoftTopologyKind::BranchAnomaly => 45.0_f64.to_radians(),
            };
            let confidence = (event.confidence.max(0.0) * other.confidence.max(0.0)).sqrt();
            let uncertainty = (event.uncertainty_fraction * other.uncertainty_fraction).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let length_score = if event.kind == SoftTopologyKind::Continuation {
                (1.0 - length_error / length_tolerance).max(0.0)
            } else {
                1.0
            };
            let direction_score = (1.0 - direction_error / 60.0_f64.to_radians()).max(0.0);
            let score = confidence
                * uncertainty
                * position_score
                * (0.5 + 0.5 * length_score)
                * (0.25 + 0.75 * direction_score);
            candidates.push(SoftTopologyMatch {
                first: first_index,
                second: second_index,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                length_error,
                score,
                geometry_consistent: direction_error <= geometry_limit,
            });
        }
    }
    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.position_error.total_cmp(&right.position_error))
    });
    let mut used_first = vec![false; first.len()];
    let mut used_second = vec![false; second.len()];
    let mut retained = Vec::new();
    for candidate in candidates {
        if used_first[candidate.first] || used_second[candidate.second] {
            continue;
        }
        used_first[candidate.first] = true;
        used_second[candidate.second] = true;
        retained.push(candidate);
    }
    let mut support = SoftTopologySupport {
        anchor_support: retained.len(),
        geometry_support: retained
            .iter()
            .filter(|candidate| candidate.geometry_consistent)
            .count(),
        weighted_support: retained.iter().map(|candidate| candidate.score).sum(),
        mean_position_error: retained
            .iter()
            .map(|candidate| candidate.position_error)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        mean_direction_error_degrees: retained
            .iter()
            .map(|candidate| candidate.direction_error_degrees)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        matches: retained,
        ..SoftTopologySupport::default()
    };
    for candidate in &support.matches {
        match first[candidate.first].kind {
            SoftTopologyKind::Continuation => support.continuation_support += 1,
            SoftTopologyKind::Junction => support.junction_support += 1,
            SoftTopologyKind::BranchAnomaly => support.branch_anomaly_support += 1,
        }
    }
    support
}

#[must_use]
pub fn candidate_bifurcation_transform_support(
    first_soft: &[SoftTopologyEvent],
    first_hard: &[RidgeTopologyEvent],
    second_soft: &[SoftTopologyEvent],
    second_hard: &[RidgeTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> SoftTopologySupport {
    let forward = candidate_to_hard_support(first_soft, second_hard, transform, max_position_error);
    let reverse = candidate_to_hard_support(
        second_soft,
        first_hard,
        transform.inverse(),
        max_position_error,
    );
    merge_candidate_support(forward, reverse)
}

fn candidate_to_hard_support(
    candidates: &[SoftTopologyEvent],
    hard: &[RidgeTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> SoftTopologySupport {
    let mut matches = Vec::new();
    for (candidate_index, candidate) in candidates.iter().enumerate() {
        if candidate.kind != SoftTopologyKind::BranchAnomaly || candidate.directions.len() < 3 {
            continue;
        }
        let (predicted_x, predicted_y) = transform.transform_point(candidate.x, candidate.y);
        for (hard_index, hard_event) in hard.iter().enumerate() {
            if hard_event.kind != RidgeTopologyKind::Bifurcation || hard_event.directions.len() < 3
            {
                continue;
            }
            let position_error = (predicted_x - hard_event.x).hypot(predicted_y - hard_event.y);
            if position_error > max_position_error {
                continue;
            }
            let direction_error = soft_direction_set_error(
                &candidate.directions,
                &hard_event.directions,
                transform.angle,
            );
            let geometry_consistent = direction_error <= 45.0_f64.to_radians();
            let confidence =
                (candidate.confidence.max(0.0) * hard_event.confidence.max(0.0)).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let direction_score = (1.0 - direction_error / 60.0_f64.to_radians()).max(0.0);
            let score = 2.0 * confidence * position_score * (0.25 + 0.75 * direction_score);
            matches.push(SoftTopologyMatch {
                first: candidate_index,
                second: hard_index,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                length_error: 0.0,
                score,
                geometry_consistent,
            });
        }
    }
    retain_best_soft_matches(matches, candidates.len(), hard.len())
}

fn retain_best_soft_matches(
    mut candidates: Vec<SoftTopologyMatch>,
    first_len: usize,
    second_len: usize,
) -> SoftTopologySupport {
    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.position_error.total_cmp(&right.position_error))
    });
    let mut used_first = vec![false; first_len];
    let mut used_second = vec![false; second_len];
    let mut retained = Vec::new();
    for candidate in candidates {
        if used_first[candidate.first] || used_second[candidate.second] {
            continue;
        }
        used_first[candidate.first] = true;
        used_second[candidate.second] = true;
        retained.push(candidate);
    }
    support_from_candidate_matches(retained)
}

fn merge_candidate_support(
    mut forward: SoftTopologySupport,
    reverse: SoftTopologySupport,
) -> SoftTopologySupport {
    forward.anchor_support += reverse.anchor_support;
    forward.geometry_support += reverse.geometry_support;
    forward.branch_anomaly_support += reverse.branch_anomaly_support;
    forward.weighted_support += reverse.weighted_support;
    let total = forward.matches.len() + reverse.matches.len();
    if total > 0 {
        forward.mean_position_error = (forward.mean_position_error * forward.matches.len() as f64
            + reverse.mean_position_error * reverse.matches.len() as f64)
            / total as f64;
        forward.mean_direction_error_degrees = (forward.mean_direction_error_degrees
            * forward.matches.len() as f64
            + reverse.mean_direction_error_degrees * reverse.matches.len() as f64)
            / total as f64;
    }
    forward.matches.extend(reverse.matches);
    forward
}

fn support_from_candidate_matches(retained: Vec<SoftTopologyMatch>) -> SoftTopologySupport {
    SoftTopologySupport {
        anchor_support: retained.len(),
        geometry_support: retained
            .iter()
            .filter(|candidate| candidate.geometry_consistent)
            .count(),
        branch_anomaly_support: retained.len(),
        weighted_support: retained.iter().map(|candidate| candidate.score).sum(),
        mean_position_error: retained
            .iter()
            .map(|candidate| candidate.position_error)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        mean_direction_error_degrees: retained
            .iter()
            .map(|candidate| candidate.direction_error_degrees)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        matches: retained,
        ..SoftTopologySupport::default()
    }
}

fn soft_topology_anchor(event: &SoftTopologyEvent) -> (f64, f64) {
    match (event.other_x, event.other_y) {
        (Some(other_x), Some(other_y)) if event.kind == SoftTopologyKind::Continuation => {
            ((event.x + other_x) * 0.5, (event.y + other_y) * 0.5)
        }
        _ => (event.x, event.y),
    }
}

fn soft_direction_set_error(first: &[f64], second: &[f64], transform_angle: f64) -> f64 {
    if first.len() != second.len() || first.is_empty() {
        return PI;
    }
    let transformed = first
        .iter()
        .map(|direction| direction + transform_angle)
        .collect::<Vec<_>>();
    let mut used = vec![false; second.len()];
    soft_direction_assignment_error(&transformed, second, &mut used, 0, 0.0).sqrt()
        / (first.len() as f64).sqrt()
}

fn soft_direction_assignment_error(
    first: &[f64],
    second: &[f64],
    used: &mut [bool],
    index: usize,
    squared_error: f64,
) -> f64 {
    if index == first.len() {
        return squared_error;
    }
    let mut best = f64::INFINITY;
    for candidate in 0..second.len() {
        if used[candidate] {
            continue;
        }
        used[candidate] = true;
        let error = circular_direction_error(first[index], second[candidate]);
        best = best.min(soft_direction_assignment_error(
            first,
            second,
            used,
            index + 1,
            squared_error + error * error,
        ));
        used[candidate] = false;
    }
    best
}
