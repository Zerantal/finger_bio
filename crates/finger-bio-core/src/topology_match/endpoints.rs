use crate::{RidgeEndpointClass, RidgeTopologyEndpoint, SimilarityTransform};

use super::{EndpointTopologyMatch, EndpointTopologySupport, circular_direction_error};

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
