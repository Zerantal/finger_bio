use std::f64::consts::PI;

use crate::{RidgeTopologyKind, SimilarityTransform, axial_angle_delta};

use super::{
    AnchorDescriptorMatch, AnchorDescriptorSupport, RidgeFlowCell, TopologyAnchorDescriptor,
    TopologyAnchorKind, TopologyPatchEvidence, TopologyPromotionConfig, circular_direction_error,
    direction_set_error,
};

#[must_use]
pub fn topology_anchor_kind_name(kind: TopologyAnchorKind) -> &'static str {
    match kind {
        TopologyAnchorKind::Ending => "ending",
        TopologyAnchorKind::Bifurcation => "bifurcation",
    }
}

#[must_use]
pub fn topology_anchor_sample_position(
    descriptor: &TopologyAnchorDescriptor,
    cell: &RidgeFlowCell,
) -> (f64, f64) {
    let cos = descriptor.reference_direction.cos();
    let sin = descriptor.reference_direction.sin();
    (
        descriptor.x + cell.dx * cos - cell.dy * sin,
        descriptor.y + cell.dx * sin + cell.dy * cos,
    )
}

#[must_use]
pub fn topology_anchor_descriptors(
    patches: &[TopologyPatchEvidence<'_>],
    config: TopologyPromotionConfig,
) -> Vec<TopologyAnchorDescriptor> {
    let mut descriptors = Vec::new();
    for patch in patches {
        let mut anchor_index = 0;
        for event in patch.topology_events {
            let kind = match event.kind {
                RidgeTopologyKind::Ending => TopologyAnchorKind::Ending,
                RidgeTopologyKind::Bifurcation => TopologyAnchorKind::Bifurcation,
                RidgeTopologyKind::Spur | RidgeTopologyKind::Gap => continue,
            };
            descriptors.push(build_topology_anchor_descriptor(
                *patch,
                anchor_index,
                kind,
                event.x,
                event.y,
                event.directions.first().copied().unwrap_or(0.0),
                event.confidence,
                event.directions.clone(),
                config,
            ));
            anchor_index += 1;
        }
    }
    descriptors
}

#[must_use]
pub fn topology_anchors_by_patch(
    patch_count: usize,
    descriptors: &[TopologyAnchorDescriptor],
) -> Vec<Vec<TopologyAnchorDescriptor>> {
    let mut by_patch = vec![Vec::new(); patch_count];
    for descriptor in descriptors {
        by_patch[descriptor.frame].push(descriptor.clone());
    }
    by_patch
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_topology_anchor_descriptor(
    patch: TopologyPatchEvidence<'_>,
    anchor_index: usize,
    kind: TopologyAnchorKind,
    x: f64,
    y: f64,
    reference_direction: f64,
    confidence: f64,
    branch_directions: Vec<f64>,
    config: TopologyPromotionConfig,
) -> TopologyAnchorDescriptor {
    let offsets = topology_anchor_descriptor_offsets(config);
    let mut cells = Vec::with_capacity(offsets.len() * offsets.len());
    let cos = reference_direction.cos();
    let sin = reference_direction.sin();
    for dy in &offsets {
        for dx in &offsets {
            let sample_x = x + dx * cos - dy * sin;
            let sample_y = y + dx * sin + dy * cos;
            let rounded_x = sample_x.round() as isize;
            let rounded_y = sample_y.round() as isize;
            let valid = rounded_x >= 0
                && rounded_y >= 0
                && rounded_x < patch.dimensions.width as isize
                && rounded_y < patch.dimensions.height as isize;
            if !valid {
                cells.push(RidgeFlowCell {
                    dx: *dx,
                    dy: *dy,
                    relative_orientation: 0.0,
                    coherence: 0.0,
                    valid: false,
                });
                continue;
            }
            let index = rounded_y as usize * patch.dimensions.width + rounded_x as usize;
            let coherence = patch.topology_coherence[index];
            let orientation = patch.topology_orientation[index];
            let relative_orientation = (orientation - reference_direction).rem_euclid(PI);
            let hard_ridge = patch.topology_binary.pixels()[index] > 0;
            cells.push(RidgeFlowCell {
                dx: *dx,
                dy: *dy,
                relative_orientation,
                coherence,
                valid: hard_ridge && coherence >= 0.05,
            });
        }
    }
    TopologyAnchorDescriptor {
        frame: patch.index,
        anchor_index,
        kind,
        x,
        y,
        reference_direction,
        confidence,
        branch_directions,
        cells,
    }
}

#[must_use]
pub fn topology_anchor_descriptor_offsets(config: TopologyPromotionConfig) -> Vec<f64> {
    let steps =
        (config.anchor_descriptor_radius / config.anchor_descriptor_spacing).ceil() as isize;
    (-steps..=steps)
        .map(|step| step as f64 * config.anchor_descriptor_spacing)
        .collect()
}

#[must_use]
pub fn topology_anchor_transform_support(
    first: &[TopologyAnchorDescriptor],
    second: &[TopologyAnchorDescriptor],
    transform: SimilarityTransform,
    max_position_error: f64,
    max_direction_error: f64,
    max_descriptor_distance: f64,
) -> AnchorDescriptorSupport {
    let mut candidates = Vec::new();
    for (first_index, descriptor) in first.iter().enumerate() {
        let (predicted_x, predicted_y) = transform.transform_point(descriptor.x, descriptor.y);
        for (second_index, other) in second.iter().enumerate() {
            if descriptor.kind != other.kind {
                continue;
            }
            let position_error = (predicted_x - other.x).hypot(predicted_y - other.y);
            if position_error > max_position_error {
                continue;
            }
            let direction_error =
                topology_anchor_direction_error(descriptor, other, transform.angle);
            if direction_error > max_direction_error {
                continue;
            }
            let Some((descriptor_distance, shared_cells)) =
                topology_anchor_descriptor_distance(descriptor, other)
            else {
                continue;
            };
            if descriptor_distance > max_descriptor_distance {
                continue;
            }
            let confidence = (descriptor.confidence.max(0.0) * other.confidence.max(0.0)).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let direction_score = (1.0 - direction_error / max_direction_error).max(0.0);
            let descriptor_score = (1.0 - descriptor_distance / max_descriptor_distance).max(0.0);
            let coverage_score = (shared_cells as f64 / 12.0).min(1.0);
            candidates.push(AnchorDescriptorMatch {
                first: first_index,
                second: second_index,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                descriptor_distance_degrees: descriptor_distance.to_degrees(),
                shared_cells,
                score: confidence
                    * position_score
                    * (0.25 + 0.75 * direction_score)
                    * (0.25 + 0.75 * descriptor_score)
                    * coverage_score,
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
    AnchorDescriptorSupport {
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
        mean_descriptor_distance_degrees: retained
            .iter()
            .map(|candidate| candidate.descriptor_distance_degrees)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        weighted_support: retained.iter().map(|candidate| candidate.score).sum(),
        matches: retained,
    }
}

#[must_use]
pub fn topology_anchor_direction_error(
    first: &TopologyAnchorDescriptor,
    second: &TopologyAnchorDescriptor,
    transform_angle: f64,
) -> f64 {
    if first.kind == TopologyAnchorKind::Bifurcation
        && first.branch_directions.len() == second.branch_directions.len()
        && !first.branch_directions.is_empty()
    {
        direction_set_error(
            &first.branch_directions,
            &second.branch_directions,
            transform_angle,
        )
    } else {
        circular_direction_error(
            first.reference_direction + transform_angle,
            second.reference_direction,
        )
    }
}

#[must_use]
pub fn topology_anchor_descriptor_distance(
    first: &TopologyAnchorDescriptor,
    second: &TopologyAnchorDescriptor,
) -> Option<(f64, usize)> {
    let mut weighted_error = 0.0;
    let mut weight_sum = 0.0;
    let mut shared_cells = 0;
    for (left, right) in first.cells.iter().zip(&second.cells) {
        if !left.valid || !right.valid {
            continue;
        }
        let weight = (left.coherence * right.coherence).sqrt();
        if weight <= 0.0 {
            continue;
        }
        let error = axial_angle_delta(left.relative_orientation, right.relative_orientation);
        weighted_error += error * weight;
        weight_sum += weight;
        shared_cells += 1;
    }
    (shared_cells >= 6 && weight_sum > 0.0).then_some((weighted_error / weight_sum, shared_cells))
}
