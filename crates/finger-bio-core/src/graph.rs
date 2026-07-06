//! Mosaic edge acceptance, cycle confirmation, expansion, and pose graphs.

#![allow(clippy::cast_precision_loss)]

mod components;
mod expansion;
mod measurement;
mod types;

pub use components::*;
pub use measurement::*;
pub use types::*;

use expansion::{
    apply_component_expansion, apply_provisional_promotion, is_corroboration_candidate,
};

/// Recompute accepted, provisional, cycle-confirmed, and expanded edge states.
pub fn apply_edge_acceptance(
    node_count: usize,
    edges: &mut [MosaicEdge],
    config: EdgeAcceptanceConfig,
) {
    for edge in &mut *edges {
        edge.accepted = false;
        edge.provisional = false;
        edge.cycle_confirmed = false;
        edge.expanded = false;
        edge.topology_anchor_confirmed = false;
        edge.promotion_support = 0;
    }
    for edge in &mut *edges {
        if is_strong(edge, config) {
            edge.accepted = true;
        }
    }
    for edge in &mut *edges {
        edge.provisional = !edge.accepted && is_corroboration_candidate(edge);
    }

    if !config.cycle_confirm {
        for edge in &mut *edges {
            if edge.accepted {
                continue;
            }
            edge.accepted = is_strong(edge, config);
        }
        apply_provisional_promotion(node_count, edges, config);
        apply_component_expansion(node_count, edges, config);
        return;
    }

    loop {
        let adjacency = accepted_adjacency(node_count, edges);
        let mut candidates: Vec<_> = edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| {
                !edge.accepted
                    && is_corroboration_candidate(edge)
                    && edge.inliers >= config.cycle_min_inliers
                    && edge.geometry_score >= config.cycle_min_geometry
                    && edge.neighbor_consistency >= config.cycle_min_neighbor
            })
            .map(|(index, _)| index)
            .collect();
        sort_edge_indices(&mut candidates, edges);
        let promoted = candidates.into_iter().find_map(|index| {
            let edge = &edges[index];
            cycle_support(
                &adjacency,
                edge,
                config.cycle_angle_error_degrees,
                config.cycle_translation_error,
            )
            .map(|support| (index, support))
        });
        let Some((index, support)) = promoted else {
            break;
        };
        edges[index].accepted = true;
        edges[index].cycle_confirmed = true;
        edges[index].promotion_support = support;
    }
    apply_provisional_promotion(node_count, edges, config);
    apply_component_expansion(node_count, edges, config);
}

fn is_strong(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
    edge.relaxed_accepted
        || (edge.base_accepted
            && edge.inliers >= config.base_min_inliers
            && (edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
                || edge.overlap_correlation >= config.base_min_correlation)
            && edge.geometry_score >= config.min_geometry
            && edge.neighbor_consistency >= config.min_neighbor)
}

fn cycle_support(
    adjacency: &[Vec<Arc>],
    edge: &MosaicEdge,
    max_angle_degrees: f64,
    max_translation: f64,
) -> Option<usize> {
    predicted_transform_between_adjacency_with_depth(adjacency, edge.a, edge.b).and_then(
        |(predicted, depth)| {
            let expected = edge.transform_ab.inverse();
            (transform_angle_error_degrees(predicted, expected) <= max_angle_degrees
                && transform_translation_error(predicted, expected) <= max_translation)
                .then_some(depth)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImageDimensions, SimilarityTransform};

    fn edge(a: usize, b: usize, tx: f64, inliers: usize, score: f64) -> MosaicEdge {
        MosaicEdge {
            a,
            b,
            transform_ab: SimilarityTransform {
                angle: 0.0,
                tx,
                ty: 0.0,
            },
            inliers,
            distinct_hypotheses: 1,
            second_best_inliers: 0,
            inlier_margin: inliers,
            hypothesis_score_margin: score,
            orientation_rms_degrees: 0.0,
            pair_distance_rms: 0.0,
            average_hamming: 10.0,
            average_spectral: 0.1,
            residual_rms: 1.0,
            inlier_spread: 10.0,
            overlap_ratio: 0.8,
            overlap_ncc: 0.8,
            overlap_correlation: 0.8,
            overlap_pixels: 100,
            neighbor_consistency: 0.8,
            neighbor_hits: 8,
            neighbor_total: 10,
            geometry_score: 80.0,
            score,
            evidence_kind: EdgeEvidenceKind::ImageAssisted,
            descriptor_geometry_accepted: true,
            descriptor_corroboration_candidate: false,
            base_accepted: true,
            accepted: false,
            relaxed_accepted: false,
            topology_anchor_confirmed: false,
            provisional: false,
            cycle_confirmed: false,
            expanded: false,
            promotion_support: 0,
        }
    }

    #[test]
    fn provisional_edge_is_promoted_by_consistent_cycle() {
        let mut edges = vec![
            edge(0, 1, 10.0, 4, 300.0),
            edge(1, 2, 10.0, 4, 290.0),
            edge(0, 2, 20.0, 2, 200.0),
        ];
        let config = EdgeAcceptanceConfig {
            expand_components: false,
            ..EdgeAcceptanceConfig::default()
        };
        apply_edge_acceptance(3, &mut edges, config);
        assert!(edges.iter().all(|edge| edge.accepted));
        assert!(edges[2].provisional);
        assert!(edges[2].cycle_confirmed);
        assert_eq!(edges[2].promotion_support, 2);
        assert_eq!(connected_components(3, &edges), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn descriptor_measurement_exposes_no_image_evidence() {
        let dimensions = ImageDimensions {
            width: 64,
            height: 80,
        };
        let edge = measure_descriptor_edge(
            DescriptorEvidence {
                index: 0,
                dimensions,
                features: &[],
            },
            DescriptorEvidence {
                index: 1,
                dimensions,
                features: &[],
            },
            EdgeMeasurementConfig::default(),
        );
        assert_eq!(edge.evidence_kind, EdgeEvidenceKind::DescriptorOnly);
        assert_eq!(edge.overlap_pixels, 0);
        assert_eq!(edge.overlap_ncc, 0.0);
        assert_eq!(edge.overlap_correlation, 0.0);
    }

    #[test]
    fn descriptor_acceptance_does_not_require_image_correlation() {
        let mut candidate = edge(0, 1, 10.0, 4, 300.0);
        candidate.evidence_kind = EdgeEvidenceKind::DescriptorOnly;
        candidate.overlap_pixels = 0;
        candidate.overlap_ncc = 0.0;
        candidate.overlap_correlation = 0.0;
        apply_edge_acceptance(
            2,
            std::slice::from_mut(&mut candidate),
            EdgeAcceptanceConfig::default(),
        );
        assert!(candidate.accepted);
    }

    #[test]
    fn inconsistent_provisional_edge_remains_rejected() {
        let mut edges = vec![
            edge(0, 1, 10.0, 4, 300.0),
            edge(1, 2, 10.0, 4, 290.0),
            edge(0, 2, 40.0, 2, 200.0),
        ];
        let config = EdgeAcceptanceConfig {
            expand_components: false,
            ..EdgeAcceptanceConfig::default()
        };
        apply_edge_acceptance(3, &mut edges, config);
        assert!(!edges[2].accepted);
        assert!(edges[2].provisional);
        assert_eq!(
            connected_components(4, &edges),
            vec![vec![0, 1, 2], vec![3]]
        );
    }

    #[test]
    fn component_expansion_requires_consistent_multi_edge_support() {
        let mut edges = vec![
            edge(0, 1, 10.0, 4, 300.0),
            edge(0, 2, 20.0, 2, 200.0),
            edge(1, 2, 10.0, 3, 190.0),
        ];
        edges[1].base_accepted = false;
        edges[2].base_accepted = false;
        apply_edge_acceptance(3, &mut edges, EdgeAcceptanceConfig::default());
        assert!(edges[1].accepted && edges[1].expanded);
        assert!(edges[2].accepted && edges[2].expanded);
    }

    #[test]
    fn descriptor_component_expansion_requires_two_consistent_candidates() {
        let mut edges = vec![
            edge(0, 1, 10.0, 4, 300.0),
            edge(0, 2, 20.0, 3, 220.0),
            edge(1, 2, 10.0, 2, 210.0),
        ];
        for edge in &mut edges {
            edge.evidence_kind = EdgeEvidenceKind::DescriptorOnly;
        }
        for edge in &mut edges[1..] {
            edge.base_accepted = false;
            edge.descriptor_geometry_accepted = false;
            edge.descriptor_corroboration_candidate = true;
        }
        apply_edge_acceptance(3, &mut edges, EdgeAcceptanceConfig::default());
        assert!(edges[1].accepted && edges[1].expanded);
        assert!(edges[2].accepted && edges[2].expanded);
        assert_eq!(edges[1].promotion_support, 2);
    }

    #[test]
    fn descriptor_component_expansion_rejects_single_edge_chaining() {
        let mut edges = vec![edge(0, 1, 10.0, 4, 300.0), edge(1, 2, 10.0, 3, 220.0)];
        for edge in &mut edges {
            edge.evidence_kind = EdgeEvidenceKind::DescriptorOnly;
        }
        edges[1].base_accepted = false;
        edges[1].descriptor_geometry_accepted = false;
        edges[1].descriptor_corroboration_candidate = true;
        apply_edge_acceptance(3, &mut edges, EdgeAcceptanceConfig::default());
        assert!(!edges[1].accepted);
        assert!(edges[1].provisional);
        assert_eq!(connected_components(3, &edges), vec![vec![0, 1], vec![2]]);
    }

    #[test]
    fn relaxed_acceptance_allows_high_overlap_low_hamming_edge() {
        let mut edges = vec![edge(0, 1, 20.0, 2, 250.0)];
        edges[0].base_accepted = false;
        edges[0].relaxed_accepted = true;
        edges[0].overlap_correlation = 0.58;
        edges[0].overlap_ratio = 0.64;
        edges[0].average_hamming = 5.5;
        edges[0].neighbor_consistency = 0.60;
        edges[0].geometry_score = 57.0;
        apply_edge_acceptance(2, &mut edges, EdgeAcceptanceConfig::default());
        assert!(edges[0].accepted);
        assert!(!edges[0].provisional);
    }

    #[test]
    fn relaxed_component_expansion_accepts_multi_edge_low_corr_support() {
        let mut edges = vec![
            edge(0, 1, 10.0, 4, 300.0),
            edge(1, 2, 20.0, 2, 220.0),
            edge(0, 2, 30.0, 2, 210.0),
        ];
        for edge in &mut edges[1..] {
            edge.base_accepted = false;
            edge.overlap_correlation = 0.0;
            edge.overlap_pixels = 0;
            edge.average_hamming = 10.0;
            edge.overlap_ratio = 0.75;
            edge.geometry_score = 60.0;
            edge.neighbor_consistency = 0.60;
        }
        apply_edge_acceptance(3, &mut edges, EdgeAcceptanceConfig::default());
        assert!(edges[1].accepted && edges[1].expanded);
        assert!(edges[2].accepted && edges[2].expanded);
    }

    #[test]
    fn cluster_expansion_accepts_two_edge_support_with_slightly_high_residual() {
        let mut edges = vec![
            edge(0, 1, 10.0, 4, 300.0),
            edge(1, 3, 20.0, 2, 240.0),
            edge(0, 3, 30.0, 2, 230.0),
        ];
        for edge in &mut edges[1..] {
            edge.base_accepted = false;
            edge.overlap_correlation = 0.0;
            edge.overlap_pixels = 0;
            edge.average_hamming = 10.0;
            edge.overlap_ratio = 0.75;
            edge.geometry_score = 60.0;
            edge.neighbor_consistency = 0.60;
            edge.residual_rms = 5.2;
        }
        apply_edge_acceptance(4, &mut edges, EdgeAcceptanceConfig::default());
        assert!(edges[1].accepted && edges[1].expanded);
        assert!(edges[2].accepted && edges[2].expanded);
    }
}
