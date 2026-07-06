use crate::{
    EdgeEvidenceKind, EdgeMeasurementConfig, MosaicEdge, RansacHypothesis, edge_geometry_score,
    feature_spread, match_features, neighbor_consistency, patch_overlap_ratio, ransac_similarity,
};

use super::{
    TopologyAnchorDescriptor, TopologyHypothesisStats, TopologyPatchEvidence,
    TopologyPromotionCandidate, TopologyPromotionConfig, average_hamming_distance,
    average_spectral_distance, topology_anchor_descriptors, topology_anchors_by_patch,
    topology_hypothesis_stats,
};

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
