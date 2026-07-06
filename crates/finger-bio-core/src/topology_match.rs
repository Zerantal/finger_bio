//! Shared topology support scoring and descriptor-only edge promotion.
//!
//! This module deliberately works from neutral patch evidence instead of the
//! CLI's real-frame or simulated-mosaic structs.  That keeps frame-stitch,
//! mosaic-sim, mosaic-batch, and mosaic-benchmark on the same topology
//! matching implementation.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::f64::consts::PI;

mod anchors;
mod promotion;
mod types;

pub use anchors::*;
pub use promotion::*;
pub use types::*;

use crate::{
    Feature, FeatureMatch, RidgeEndpointClass, RidgeTopologyEndpoint, RidgeTopologyEvent,
    RidgeTopologyKind, SimilarityTransform, SoftTopologyEvent, SoftTopologyKind, spectral_distance,
};

#[must_use]
pub fn topology_hypothesis_stats(
    patches: &[TopologyPatchEvidence<'_>],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
    config: TopologyPromotionConfig,
) -> TopologyHypothesisStats {
    let event_support = topology_transform_support(
        patches[first].topology_events,
        patches[second].topology_events,
        transform,
        config.hard_max_position_error,
    );
    let endpoint_support = endpoint_topology_transform_support(
        patches[first].topology_endpoints,
        patches[second].topology_endpoints,
        transform,
        config.endpoint_max_position_error,
        config.endpoint_max_direction_error,
    );
    let anchor_support = topology_anchor_transform_support(
        &anchors_by_patch[first],
        &anchors_by_patch[second],
        transform,
        config.anchor_max_position_error,
        config.anchor_max_direction_error,
        config.anchor_max_descriptor_distance,
    );
    let topology_support = event_support.ending
        + event_support.bifurcation
        + event_support.gap
        + endpoint_support.ordinary_support;
    let topology_weighted_support = topology_weighted_support(
        event_support.ending,
        event_support.bifurcation,
        event_support.gap,
        endpoint_support.ordinary_support,
    );
    let topology_combined_weighted_support = topology_combined_weighted_support(
        topology_weighted_support,
        anchor_support.weighted_support,
        config,
    );
    TopologyHypothesisStats {
        topology_support,
        topology_weighted_support,
        topology_combined_weighted_support,
        ending_support: event_support.ending,
        bifurcation_support: event_support.bifurcation,
        gap_support: event_support.gap,
        ordinary_endpoint_support: endpoint_support.ordinary_support,
        border_endpoint_matches: endpoint_support.border_matches,
        uncertain_endpoint_matches: endpoint_support.uncertain_matches,
        mean_topology_error: event_support.mean_position_error,
        mean_endpoint_position_error: endpoint_support.mean_position_error,
        mean_endpoint_direction_error_degrees: endpoint_support.mean_direction_error_degrees,
        anchor_descriptor_matches: anchor_support.matches.len(),
        anchor_descriptor_weighted_support: anchor_support.weighted_support,
        mean_anchor_descriptor_position_error: anchor_support.mean_position_error,
        mean_anchor_descriptor_direction_error_degrees: anchor_support.mean_direction_error_degrees,
        mean_anchor_descriptor_distance_degrees: anchor_support.mean_descriptor_distance_degrees,
    }
}

#[must_use]
pub fn topology_transform_support(
    first: &[RidgeTopologyEvent],
    second: &[RidgeTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> TopologyEventSupport {
    let mut used = vec![false; second.len()];
    let mut support = TopologyEventSupport::default();
    let mut error_sum = 0.0;
    let mut matches = 0;
    for event in first {
        let (x, y) = topology_event_anchor(event);
        let (predicted_x, predicted_y) = transform.transform_point(x, y);
        let candidate = second
            .iter()
            .enumerate()
            .filter(|(index, other)| {
                !used[*index]
                    && other.kind == event.kind
                    && topology_gap_lengths_compatible(event, other)
            })
            .map(|(index, other)| {
                let (other_x, other_y) = topology_event_anchor(other);
                (index, (predicted_x - other_x).hypot(predicted_y - other_y))
            })
            .filter(|(_, error)| *error <= max_position_error)
            .min_by(|left, right| left.1.total_cmp(&right.1));
        let Some((index, error)) = candidate else {
            continue;
        };
        used[index] = true;
        error_sum += error;
        matches += 1;
        match event.kind {
            RidgeTopologyKind::Ending => support.ending += 1,
            RidgeTopologyKind::Bifurcation => support.bifurcation += 1,
            RidgeTopologyKind::Gap => support.gap += 1,
        }
    }
    support.mean_position_error = if matches == 0 {
        0.0
    } else {
        error_sum / matches as f64
    };
    support
}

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
            if event.kind == SoftTopologyKind::BranchAnomaly {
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
                SoftTopologyKind::BranchAnomaly => 0.0,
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
            SoftTopologyKind::BranchAnomaly => {}
        }
    }
    support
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

#[must_use]
pub fn topology_event_anchor(event: &RidgeTopologyEvent) -> (f64, f64) {
    match (event.other_x, event.other_y) {
        (Some(other_x), Some(other_y)) => ((event.x + other_x) * 0.5, (event.y + other_y) * 0.5),
        _ => (event.x, event.y),
    }
}

#[must_use]
pub fn topology_gap_lengths_compatible(
    first: &RidgeTopologyEvent,
    second: &RidgeTopologyEvent,
) -> bool {
    match (first.gap_length, second.gap_length) {
        (Some(first), Some(second)) => (first - second).abs() <= 3.0,
        (None, None) => true,
        _ => false,
    }
}

#[must_use]
pub fn topology_weighted_support(
    ending: usize,
    bifurcation: usize,
    gap: usize,
    ordinary_endpoint: usize,
) -> usize {
    ending + ordinary_endpoint + bifurcation * 3 + gap * 2
}

#[must_use]
pub fn topology_combined_weighted_support(
    topology_weighted_support: usize,
    anchor_descriptor_weighted_support: f64,
    config: TopologyPromotionConfig,
) -> f64 {
    topology_weighted_support as f64
        + anchor_descriptor_weighted_support * config.anchor_combined_support_weight
}

#[must_use]
pub fn endpoint_topology_transform_support(
    first: &[RidgeTopologyEndpoint],
    second: &[RidgeTopologyEndpoint],
    transform: SimilarityTransform,
    max_position_error: f64,
    max_direction_error: f64,
) -> EndpointTopologySupport {
    let mut candidates = Vec::new();
    for (first_index, endpoint) in first.iter().enumerate() {
        let (predicted_x, predicted_y) = transform.transform_point(endpoint.x, endpoint.y);
        let predicted_direction = endpoint.outward_direction + transform.angle;
        for (second_index, other) in second.iter().enumerate() {
            if endpoint.class != other.class {
                continue;
            }
            let position_error = (predicted_x - other.x).hypot(predicted_y - other.y);
            if position_error > max_position_error {
                continue;
            }
            let direction_error =
                circular_direction_error(predicted_direction, other.outward_direction);
            if direction_error > max_direction_error {
                continue;
            }
            let confidence = (endpoint.confidence.max(0.0) * other.confidence.max(0.0)).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let direction_score = (1.0 - direction_error / max_direction_error).max(0.0);
            let hard_support = endpoint.class == RidgeEndpointClass::Ordinary;
            let class_weight = if hard_support { 1.0 } else { 0.35 };
            candidates.push(EndpointTopologyMatch {
                first: first_index,
                second: second_index,
                class: endpoint.class,
                hard_support,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                score: class_weight * confidence * position_score * (0.25 + 0.75 * direction_score),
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
    let ordinary_support = retained
        .iter()
        .filter(|candidate| candidate.class == RidgeEndpointClass::Ordinary)
        .count();
    let border_matches = retained
        .iter()
        .filter(|candidate| candidate.class == RidgeEndpointClass::BorderTruncated)
        .count();
    let uncertain_matches = retained
        .iter()
        .filter(|candidate| candidate.class == RidgeEndpointClass::UncertaintyTruncated)
        .count();
    EndpointTopologySupport {
        ordinary_support,
        border_matches,
        uncertain_matches,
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
    }
}

#[must_use]
pub fn direction_set_error(first: &[f64], second: &[f64], transform_angle: f64) -> f64 {
    if first.len() != second.len() || first.is_empty() {
        return PI;
    }
    let transformed = first
        .iter()
        .map(|direction| direction + transform_angle)
        .collect::<Vec<_>>();
    let mut used = vec![false; second.len()];
    direction_assignment_error(&transformed, second, &mut used, 0, 0.0).sqrt()
        / (first.len() as f64).sqrt()
}

fn direction_assignment_error(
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
        best = best.min(direction_assignment_error(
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

#[must_use]
pub fn circular_direction_error(first: f64, second: f64) -> f64 {
    let delta = (first - second).rem_euclid(2.0 * PI);
    delta.min(2.0 * PI - delta)
}

#[must_use]
pub fn average_hamming_distance(
    first: &[Feature],
    second: &[Feature],
    inliers: &[FeatureMatch],
) -> f64 {
    if inliers.is_empty() {
        return 9_999.0;
    }
    inliers
        .iter()
        .map(|candidate| {
            first[candidate.a]
                .descriptor
                .hamming_distance(&second[candidate.b].descriptor) as f64
        })
        .sum::<f64>()
        / inliers.len() as f64
}

#[must_use]
pub fn average_spectral_distance(
    first: &[Feature],
    second: &[Feature],
    inliers: &[FeatureMatch],
) -> f64 {
    if inliers.is_empty() {
        return 9_999.0;
    }
    inliers
        .iter()
        .map(|candidate| {
            spectral_distance(&first[candidate.a].spectral, &second[candidate.b].spectral)
        })
        .sum::<f64>()
        / inliers.len() as f64
}
