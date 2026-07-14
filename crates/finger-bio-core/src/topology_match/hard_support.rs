use crate::{RidgeTopologyEvent, RidgeTopologyKind, SimilarityTransform};

use super::{TopologyEventSupport, TopologyPromotionConfig};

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
            RidgeTopologyKind::Spur => {}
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
    soft_hard_weighted_support: f64,
    config: TopologyPromotionConfig,
) -> f64 {
    topology_weighted_support as f64
        + anchor_descriptor_weighted_support * config.anchor_combined_support_weight
        + soft_hard_weighted_support * config.soft_hard_combined_support_weight
}
