//! Descriptor-only verification policy and support evidence.

use std::collections::HashMap;

use crate::{
    EdgeAcceptanceConfig, EdgeMeasurementConfig, Feature, MosaicEdge, SimilarityTransform,
    match_features, ransac_similarity, transform_angle_error_degrees, transform_translation_error,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DescriptorRarity {
    pub frame_frequency: usize,
    pub cross_component_frequency: usize,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerificationRarityEvidence {
    pub rare_inliers: usize,
    pub rarity_sum: f64,
    pub rarity_mean: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerificationPolicy {
    pub independent_high_inliers: usize,
    pub independent_high_max_hamming: f64,
    pub independent_mid_inliers: usize,
    pub independent_mid_max_hamming: f64,
    pub independent_low_inliers: usize,
    pub independent_low_max_hamming: f64,
    pub profile_min_inliers: usize,
    pub profile_max_hamming: f64,
    pub rarity_min_inliers: usize,
    pub rarity_max_hamming: f64,
    pub rarity_min_rare_inliers: usize,
    pub rarity_min_sum: f64,
    pub rarity_min_mean: f64,
    pub max_pair_distance_rms: f64,
    pub max_residual_rms: f64,
    pub min_inlier_spread: f64,
    pub min_neighbor_consistency: f64,
    pub min_geometry_score: f64,
}

impl Default for VerificationPolicy {
    fn default() -> Self {
        Self {
            independent_high_inliers: 5,
            independent_high_max_hamming: 32.0,
            independent_mid_inliers: 4,
            independent_mid_max_hamming: 14.0,
            independent_low_inliers: 3,
            independent_low_max_hamming: 10.0,
            profile_min_inliers: 5,
            profile_max_hamming: 16.0,
            rarity_min_inliers: 3,
            rarity_max_hamming: 32.0,
            rarity_min_rare_inliers: 1,
            rarity_min_sum: 1.2,
            rarity_min_mean: 0.4,
            max_pair_distance_rms: 4.0,
            max_residual_rms: 6.0,
            min_inlier_spread: 8.0,
            min_neighbor_consistency: 0.25,
            min_geometry_score: 40.0,
        }
    }
}

impl VerificationPolicy {
    #[must_use]
    pub fn strict_edge(self, edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
        edge.base_accepted
            && edge.inliers >= config.base_min_inliers
            && edge.geometry_score >= config.min_geometry
            && edge.neighbor_consistency >= config.min_neighbor
    }

    #[must_use]
    pub fn legacy_composite_edge(self, edge: &MosaicEdge) -> bool {
        (edge.inliers >= 5 && edge.average_hamming <= 32.0)
            || (edge.inliers >= 4 && edge.average_hamming <= 16.0)
            || (edge.inliers >= 3 && edge.average_hamming <= 12.0)
    }

    #[must_use]
    pub fn independent_edge(self, edge: &MosaicEdge) -> bool {
        self.metrics_accept(
            edge.inliers,
            edge.average_hamming,
            edge.pair_distance_rms,
            edge.residual_rms,
            edge.inlier_spread,
            edge.neighbor_consistency,
            edge.geometry_score,
        )
    }

    #[must_use]
    pub fn profile_witness_edge(self, edge: &MosaicEdge) -> bool {
        self.profile_metrics_accept(
            edge.inliers,
            edge.average_hamming,
            edge.pair_distance_rms,
            edge.residual_rms,
            edge.inlier_spread,
            edge.neighbor_consistency,
            edge.geometry_score,
        )
    }

    #[must_use]
    pub fn rarity_secondary_edge(
        self,
        edge: &MosaicEdge,
        rarity: VerificationRarityEvidence,
    ) -> bool {
        edge.inliers >= self.rarity_min_inliers
            && edge.average_hamming <= self.rarity_max_hamming
            && self.geometry_metrics_accept(
                edge.pair_distance_rms,
                edge.residual_rms,
                edge.inlier_spread,
                edge.neighbor_consistency,
                edge.geometry_score,
            )
            && rarity.rare_inliers >= self.rarity_min_rare_inliers
            && rarity.rarity_sum >= self.rarity_min_sum
            && rarity.rarity_mean >= self.rarity_min_mean
    }

    #[must_use]
    pub fn metrics_accept(
        self,
        inliers: usize,
        average_hamming: f64,
        pair_distance_rms: f64,
        residual_rms: f64,
        inlier_spread: f64,
        neighbor_consistency: f64,
        geometry_score: f64,
    ) -> bool {
        ((inliers >= self.independent_high_inliers
            && average_hamming <= self.independent_high_max_hamming)
            || (inliers >= self.independent_mid_inliers
                && average_hamming <= self.independent_mid_max_hamming)
            || (inliers >= self.independent_low_inliers
                && average_hamming <= self.independent_low_max_hamming))
            && self.geometry_metrics_accept(
                pair_distance_rms,
                residual_rms,
                inlier_spread,
                neighbor_consistency,
                geometry_score,
            )
    }

    #[must_use]
    pub fn profile_metrics_accept(
        self,
        inliers: usize,
        average_hamming: f64,
        pair_distance_rms: f64,
        residual_rms: f64,
        inlier_spread: f64,
        neighbor_consistency: f64,
        geometry_score: f64,
    ) -> bool {
        inliers >= self.profile_min_inliers
            && average_hamming <= self.profile_max_hamming
            && self.geometry_metrics_accept(
                pair_distance_rms,
                residual_rms,
                inlier_spread,
                neighbor_consistency,
                geometry_score,
            )
    }

    fn geometry_metrics_accept(
        self,
        pair_distance_rms: f64,
        residual_rms: f64,
        inlier_spread: f64,
        neighbor_consistency: f64,
        geometry_score: f64,
    ) -> bool {
        pair_distance_rms <= self.max_pair_distance_rms
            && residual_rms <= self.max_residual_rms
            && inlier_spread >= self.min_inlier_spread
            && neighbor_consistency >= self.min_neighbor_consistency
            && geometry_score >= self.min_geometry_score
    }
}

#[must_use]
pub fn descriptor_rarity_weight(frame_count: usize, frame_frequency: usize) -> f64 {
    let normalization = ((frame_count + 1) as f64).ln() + 1.0;
    (((frame_count + 1) as f64 / (frame_frequency + 1) as f64).ln() + 1.0) / normalization
}

#[must_use]
pub fn verification_rarity_evidence(
    enrollment: &[Feature],
    probe: &[Feature],
    measurement: EdgeMeasurementConfig,
    rarity: &[DescriptorRarity],
) -> VerificationRarityEvidence {
    let matches = match_features(enrollment, probe, measurement.matching);
    let ransac = ransac_similarity(enrollment, probe, &matches, measurement.ransac_error);
    let rarity_sum = ransac
        .inliers
        .iter()
        .map(|inlier| rarity[inlier.a].weight)
        .sum::<f64>();
    VerificationRarityEvidence {
        rare_inliers: ransac
            .inliers
            .iter()
            .filter(|inlier| rarity[inlier.a].frame_frequency <= 1)
            .count(),
        rarity_sum,
        rarity_mean: if ransac.inliers.is_empty() {
            0.0
        } else {
            rarity_sum / ransac.inliers.len() as f64
        },
    }
}

#[must_use]
pub fn best_probe_pose_support(
    edges: &[MosaicEdge],
    enrollment_indexes: &[usize],
    component_ids: &[usize],
    enrollment_poses: &[Option<SimilarityTransform>],
    config: EdgeAcceptanceConfig,
) -> (Option<usize>, usize) {
    let mut predictions: HashMap<usize, Vec<(usize, SimilarityTransform)>> = HashMap::new();
    for (edge_index, edge) in edges.iter().enumerate() {
        if !edge.descriptor_corroboration_candidate {
            continue;
        }
        let enrollment_index = enrollment_indexes[edge_index];
        let Some(enrollment_pose) = enrollment_poses[enrollment_index] else {
            continue;
        };
        predictions
            .entry(component_ids[enrollment_index])
            .or_default()
            .push((
                edge_index,
                enrollment_pose.compose(edge.transform_ab.inverse()),
            ));
    }
    let mut best = (None, 0_usize, 0_usize);
    for (component, candidates) in predictions {
        for (_, anchor) in &candidates {
            let support: Vec<_> = candidates
                .iter()
                .filter(|(_, candidate)| {
                    transform_angle_error_degrees(*anchor, *candidate)
                        <= config.expand_angle_error_degrees
                        && transform_translation_error(*anchor, *candidate)
                            <= config.expand_translation_error
                })
                .collect();
            let strong = support
                .iter()
                .filter(|(edge_index, _)| {
                    edges[*edge_index].inliers >= config.expand_strong_inliers
                })
                .count();
            if strong >= config.expand_min_strong_support
                && (support.len() > best.1 || (support.len() == best.1 && strong > best.2))
            {
                best = (Some(component), support.len(), strong);
            }
        }
    }
    (best.0, best.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_policy_requires_descriptor_and_geometry_evidence() {
        let policy = VerificationPolicy::default();
        assert!(policy.metrics_accept(3, 10.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(policy.metrics_accept(5, 32.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(policy.metrics_accept(4, 14.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(!policy.metrics_accept(3, 10.0, 4.0, 6.0, 8.0, 0.24, 40.0));
        assert!(!policy.metrics_accept(3, 11.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(!policy.metrics_accept(4, 17.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(!policy.metrics_accept(4, 15.0, 4.0, 6.0, 8.0, 0.25, 40.0));
    }

    #[test]
    fn profile_witness_is_strong_and_bounded() {
        let policy = VerificationPolicy::default();
        assert!(policy.profile_metrics_accept(5, 16.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(!policy.profile_metrics_accept(4, 16.0, 4.0, 6.0, 8.0, 0.25, 40.0));
        assert!(!policy.profile_metrics_accept(5, 16.01, 4.0, 6.0, 8.0, 0.25, 40.0));
    }

    #[test]
    fn descriptor_rarity_decreases_with_frame_frequency() {
        assert!(descriptor_rarity_weight(20, 0) > descriptor_rarity_weight(20, 4));
        assert!(descriptor_rarity_weight(20, 4) > descriptor_rarity_weight(20, 19));
    }
}
