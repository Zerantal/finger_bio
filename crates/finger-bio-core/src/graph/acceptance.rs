use super::{
    EdgeAcceptanceConfig, EdgeEvidenceKind, MosaicEdge,
    components::{
        Arc, accepted_adjacency, predicted_transform_between_adjacency_with_depth,
        sort_edge_indices, transform_angle_error_degrees, transform_translation_error,
    },
    expansion::{
        apply_component_expansion, apply_provisional_promotion, is_corroboration_candidate,
    },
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
        edge.probabilistic_promoted = false;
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
            && !uncorroborated_low_inlier_descriptor_base(edge, config)
            && (edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
                || edge.overlap_correlation >= config.base_min_correlation)
            && edge.geometry_score >= config.min_geometry
            && edge.neighbor_consistency >= config.min_neighbor)
}

fn uncorroborated_low_inlier_descriptor_base(
    edge: &MosaicEdge,
    config: EdgeAcceptanceConfig,
) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && edge.inliers <= config.base_low_inlier_max_inliers
        && edge.inlier_margin < config.base_low_inlier_min_inlier_margin
}

pub(super) fn cycle_support(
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
