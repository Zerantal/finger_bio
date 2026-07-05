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

use crate::{
    EdgeEvidenceKind, EdgeMeasurementConfig, Feature, FeatureMatch, GrayImage, ImageDimensions,
    MosaicEdge, RansacHypothesis, RidgeEndpointClass, RidgeTopologyEndpoint, RidgeTopologyEvent,
    RidgeTopologyKind, SimilarityTransform, SoftTopologyEvent, SoftTopologyKind, axial_angle_delta,
    edge_geometry_score, feature_spread, match_features, neighbor_consistency, patch_overlap_ratio,
    ransac_similarity, spectral_distance,
};

/// Topology and descriptor evidence for one frame/patch.
#[derive(Clone, Copy, Debug)]
pub struct TopologyPatchEvidence<'a> {
    pub index: usize,
    pub dimensions: ImageDimensions,
    pub features: &'a [Feature],
    pub topology_binary: &'a GrayImage,
    pub topology_events: &'a [RidgeTopologyEvent],
    pub topology_endpoints: &'a [RidgeTopologyEndpoint],
    pub topology_orientation: &'a [f64],
    pub topology_coherence: &'a [f64],
}

/// Tunable thresholds for topology-anchored scoring and promotion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopologyPromotionConfig {
    pub anchor_descriptor_spacing: f64,
    pub anchor_descriptor_radius: f64,
    pub anchor_combined_support_weight: f64,
    pub min_combined_support: f64,
    pub min_anchor_support: f64,
    pub min_hard_support: usize,
    pub max_hamming: f64,
    pub max_residual: f64,
    pub max_orientation_rms_degrees: f64,
    pub max_pair_distance_rms: f64,
    pub min_inliers: usize,
    pub hard_max_position_error: f64,
    pub endpoint_max_position_error: f64,
    pub endpoint_max_direction_error: f64,
    pub anchor_max_position_error: f64,
    pub anchor_max_direction_error: f64,
    pub anchor_max_descriptor_distance: f64,
}

impl Default for TopologyPromotionConfig {
    fn default() -> Self {
        Self {
            anchor_descriptor_spacing: 8.0,
            anchor_descriptor_radius: 96.0,
            anchor_combined_support_weight: 3.0,
            min_combined_support: 4.0,
            min_anchor_support: 0.15,
            min_hard_support: 2,
            max_hamming: 40.0,
            max_residual: 8.0,
            max_orientation_rms_degrees: 4.0,
            max_pair_distance_rms: 3.5,
            min_inliers: 3,
            hard_max_position_error: 5.0,
            endpoint_max_position_error: 5.0,
            endpoint_max_direction_error: 35.0_f64.to_radians(),
            anchor_max_position_error: 6.0,
            anchor_max_direction_error: 45.0_f64.to_radians(),
            anchor_max_descriptor_distance: 35.0_f64.to_radians(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TopologyAnchorKind {
    Ending,
    Bifurcation,
}

#[derive(Clone, Debug)]
pub struct TopologyAnchorDescriptor {
    pub frame: usize,
    pub anchor_index: usize,
    pub kind: TopologyAnchorKind,
    pub x: f64,
    pub y: f64,
    pub reference_direction: f64,
    pub confidence: f64,
    pub branch_directions: Vec<f64>,
    pub cells: Vec<RidgeFlowCell>,
}

#[derive(Clone, Copy, Debug)]
pub struct RidgeFlowCell {
    pub dx: f64,
    pub dy: f64,
    pub relative_orientation: f64,
    pub coherence: f64,
    pub valid: bool,
}

#[derive(Clone, Debug, Default)]
pub struct AnchorDescriptorSupport {
    pub matches: Vec<AnchorDescriptorMatch>,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub mean_descriptor_distance_degrees: f64,
    pub weighted_support: f64,
}

#[derive(Clone, Debug)]
pub struct AnchorDescriptorMatch {
    pub first: usize,
    pub second: usize,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub descriptor_distance_degrees: f64,
    pub shared_cells: usize,
    pub score: f64,
}

#[derive(Clone, Debug, Default)]
pub struct EndpointTopologySupport {
    pub ordinary_support: usize,
    pub border_matches: usize,
    pub uncertain_matches: usize,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub matches: Vec<EndpointTopologyMatch>,
}

#[derive(Clone, Debug)]
pub struct EndpointTopologyMatch {
    pub first: usize,
    pub second: usize,
    pub class: RidgeEndpointClass,
    pub hard_support: bool,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub score: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TopologyEventSupport {
    pub ending: usize,
    pub bifurcation: usize,
    pub gap: usize,
    pub mean_position_error: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SoftTopologySupport {
    pub anchor_support: usize,
    pub geometry_support: usize,
    pub continuation_support: usize,
    pub junction_support: usize,
    pub weighted_support: f64,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub matches: Vec<SoftTopologyMatch>,
}

#[derive(Clone, Debug)]
pub struct SoftTopologyMatch {
    pub first: usize,
    pub second: usize,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub length_error: f64,
    pub score: f64,
    pub geometry_consistent: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TopologyHypothesisStats {
    pub topology_support: usize,
    pub topology_weighted_support: usize,
    pub topology_combined_weighted_support: f64,
    pub ending_support: usize,
    pub bifurcation_support: usize,
    pub gap_support: usize,
    pub ordinary_endpoint_support: usize,
    pub border_endpoint_matches: usize,
    pub uncertain_endpoint_matches: usize,
    pub mean_topology_error: f64,
    pub mean_endpoint_position_error: f64,
    pub mean_endpoint_direction_error_degrees: f64,
    pub anchor_descriptor_matches: usize,
    pub anchor_descriptor_weighted_support: f64,
    pub mean_anchor_descriptor_position_error: f64,
    pub mean_anchor_descriptor_direction_error_degrees: f64,
    pub mean_anchor_descriptor_distance_degrees: f64,
}

#[derive(Clone, Debug)]
pub struct TopologyPromotionCandidate {
    pub transform: SimilarityTransform,
    pub stats: TopologyHypothesisStats,
    pub inliers: usize,
    pub average_hamming: f64,
    pub average_spectral: f64,
    pub residual_rms: f64,
    pub inlier_spread: f64,
    pub orientation_rms_degrees: f64,
    pub pair_distance_rms: f64,
    pub overlap_ratio: f64,
    pub neighbor_consistency: f64,
    pub neighbor_hits: usize,
    pub neighbor_total: usize,
    pub geometry_score: f64,
    pub score: f64,
}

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

pub fn apply_combined_topology_promotion(
    patches: &[TopologyPatchEvidence<'_>],
    edges: &mut [MosaicEdge],
    measurement: EdgeMeasurementConfig,
    config: TopologyPromotionConfig,
) {
    let anchor_descriptors = topology_anchor_descriptors(patches, config);
    let anchors_by_patch = topology_anchors_by_patch(patches.len(), &anchor_descriptors);
    for edge in edges {
        if edge.accepted || !combined_topology_promotion_descriptor_gate(edge, config) {
            continue;
        }
        if let Some(candidate) = best_combined_topology_promotion_candidate(
            patches,
            &anchors_by_patch,
            edge,
            measurement,
            config,
        ) {
            apply_topology_promotion_candidate(edge, &candidate);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn best_combined_topology_promotion_candidate(
    patches: &[TopologyPatchEvidence<'_>],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    edge: &MosaicEdge,
    measurement: EdgeMeasurementConfig,
    config: TopologyPromotionConfig,
) -> Option<TopologyPromotionCandidate> {
    let selected_stats = topology_hypothesis_stats(
        patches,
        anchors_by_patch,
        edge.a,
        edge.b,
        edge.transform_ab,
        config,
    );
    if !combined_topology_support_promotes(&selected_stats, config) {
        return None;
    }
    let mut best = Some(topology_promotion_candidate_from_edge(edge, selected_stats));

    let tentative = match_features(
        patches[edge.a].features,
        patches[edge.b].features,
        measurement.matching,
    );
    let ransac = ransac_similarity(
        patches[edge.a].features,
        patches[edge.b].features,
        &tentative,
        measurement.ransac_error,
    );
    for hypothesis in &ransac.hypotheses {
        let Some(candidate) = topology_promotion_candidate_from_hypothesis(
            patches,
            anchors_by_patch,
            edge,
            hypothesis,
            measurement,
            config,
        ) else {
            continue;
        };
        if !combined_topology_promotion_candidate_gate(&candidate, config)
            || !combined_topology_support_promotes(&candidate.stats, config)
        {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|current| topology_promotion_candidate_should_replace(current, &candidate))
        {
            best = Some(candidate);
        }
    }
    best
}

#[must_use]
pub fn topology_promotion_candidate_should_replace(
    current: &TopologyPromotionCandidate,
    candidate: &TopologyPromotionCandidate,
) -> bool {
    let combined_gain = candidate.stats.topology_combined_weighted_support
        - current.stats.topology_combined_weighted_support;
    if combined_gain < 1.0 {
        return false;
    }
    if candidate.orientation_rms_degrees > current.orientation_rms_degrees + 2.0 {
        return false;
    }
    if candidate.pair_distance_rms > current.pair_distance_rms + 0.75 {
        return false;
    }
    if candidate.residual_rms > current.residual_rms + 1.0 {
        return false;
    }
    candidate
        .stats
        .topology_combined_weighted_support
        .total_cmp(&current.stats.topology_combined_weighted_support)
        .then_with(|| candidate.inliers.cmp(&current.inliers))
        .then_with(|| candidate.score.total_cmp(&current.score))
        .is_gt()
}

#[must_use]
pub fn topology_promotion_candidate_from_edge(
    edge: &MosaicEdge,
    stats: TopologyHypothesisStats,
) -> TopologyPromotionCandidate {
    TopologyPromotionCandidate {
        transform: edge.transform_ab,
        stats,
        inliers: edge.inliers,
        average_hamming: edge.average_hamming,
        average_spectral: edge.average_spectral,
        residual_rms: edge.residual_rms,
        inlier_spread: edge.inlier_spread,
        orientation_rms_degrees: edge.orientation_rms_degrees,
        pair_distance_rms: edge.pair_distance_rms,
        overlap_ratio: edge.overlap_ratio,
        neighbor_consistency: edge.neighbor_consistency,
        neighbor_hits: edge.neighbor_hits,
        neighbor_total: edge.neighbor_total,
        geometry_score: edge.geometry_score,
        score: edge.score,
    }
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn topology_promotion_candidate_from_hypothesis(
    patches: &[TopologyPatchEvidence<'_>],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    edge: &MosaicEdge,
    hypothesis: &RansacHypothesis,
    measurement: EdgeMeasurementConfig,
    config: TopologyPromotionConfig,
) -> Option<TopologyPromotionCandidate> {
    if hypothesis.inliers.is_empty() {
        return None;
    }
    let first = patches[edge.a].features;
    let second = patches[edge.b].features;
    let average_hamming = average_hamming_distance(first, second, &hypothesis.inliers);
    let average_spectral = average_spectral_distance(first, second, &hypothesis.inliers);
    let first_inliers = hypothesis
        .inliers
        .iter()
        .map(|candidate| &first[candidate.a])
        .collect::<Vec<_>>();
    let second_inliers = hypothesis
        .inliers
        .iter()
        .map(|candidate| &second[candidate.b])
        .collect::<Vec<_>>();
    let inlier_spread = feature_spread(&first_inliers).min(feature_spread(&second_inliers));
    let dimensions = patches[edge.a].dimensions;
    let overlap_ratio =
        patch_overlap_ratio(dimensions.width, dimensions.height, hypothesis.transform, 4);
    let neighbor = neighbor_consistency(
        first,
        second,
        &hypothesis.inliers,
        hypothesis.transform,
        28.0,
        7.0,
        35.0_f64.to_radians(),
    );
    let geometry_score = edge_geometry_score(
        hypothesis.inliers.len(),
        average_hamming,
        hypothesis.residual_rms,
        measurement.ransac_error,
        overlap_ratio,
        neighbor.ratio,
    );
    let stats = topology_hypothesis_stats(
        patches,
        anchors_by_patch,
        edge.a,
        edge.b,
        hypothesis.transform,
        config,
    );
    let score = hypothesis.inliers.len() as f64 * 100.0 + geometry_score
        - average_hamming
        - hypothesis.residual_rms * 5.0
        - measurement.matching.spectral_weight * average_spectral;
    Some(TopologyPromotionCandidate {
        transform: hypothesis.transform,
        stats,
        inliers: hypothesis.inliers.len(),
        average_hamming,
        average_spectral,
        residual_rms: hypothesis.residual_rms,
        inlier_spread,
        orientation_rms_degrees: hypothesis.orientation_rms_degrees,
        pair_distance_rms: hypothesis.pair_distance_rms,
        overlap_ratio,
        neighbor_consistency: neighbor.ratio,
        neighbor_hits: neighbor.hits,
        neighbor_total: neighbor.total,
        geometry_score,
        score,
    })
}

pub fn apply_topology_promotion_candidate(
    edge: &mut MosaicEdge,
    candidate: &TopologyPromotionCandidate,
) {
    edge.accepted = true;
    edge.topology_anchor_confirmed = true;
    edge.promotion_support = candidate.stats.anchor_descriptor_matches;
    edge.transform_ab = candidate.transform;
    edge.inliers = candidate.inliers;
    edge.average_hamming = candidate.average_hamming;
    edge.average_spectral = candidate.average_spectral;
    edge.residual_rms = candidate.residual_rms;
    edge.inlier_spread = candidate.inlier_spread;
    edge.orientation_rms_degrees = candidate.orientation_rms_degrees;
    edge.pair_distance_rms = candidate.pair_distance_rms;
    edge.overlap_ratio = candidate.overlap_ratio;
    edge.neighbor_consistency = candidate.neighbor_consistency;
    edge.neighbor_hits = candidate.neighbor_hits;
    edge.neighbor_total = candidate.neighbor_total;
    edge.geometry_score = candidate.geometry_score;
    edge.score = candidate.score;
}

#[must_use]
pub fn combined_topology_promotion_descriptor_gate(
    edge: &MosaicEdge,
    config: TopologyPromotionConfig,
) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && edge.inliers >= config.min_inliers
        && edge.average_hamming <= config.max_hamming
        && edge.residual_rms <= config.max_residual
        && edge.orientation_rms_degrees <= config.max_orientation_rms_degrees
        && edge.pair_distance_rms <= config.max_pair_distance_rms
}

#[must_use]
pub fn combined_topology_promotion_candidate_gate(
    candidate: &TopologyPromotionCandidate,
    config: TopologyPromotionConfig,
) -> bool {
    candidate.inliers >= config.min_inliers
        && candidate.average_hamming <= config.max_hamming
        && candidate.residual_rms <= config.max_residual
        && candidate.orientation_rms_degrees <= config.max_orientation_rms_degrees
        && candidate.pair_distance_rms <= config.max_pair_distance_rms
}

#[must_use]
pub fn combined_topology_support_promotes(
    stats: &TopologyHypothesisStats,
    config: TopologyPromotionConfig,
) -> bool {
    stats.topology_combined_weighted_support >= config.min_combined_support
        && stats.anchor_descriptor_weighted_support >= config.min_anchor_support
        && stats.topology_weighted_support >= config.min_hard_support
}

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
                RidgeTopologyKind::Gap => continue,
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
