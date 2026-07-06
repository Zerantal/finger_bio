use std::collections::{HashMap, HashSet};

use crate::SimilarityTransform;

use super::{
    EdgeAcceptanceConfig, EdgeEvidenceKind, MosaicEdge,
    acceptance::cycle_support,
    components::{
        accepted_adjacency, connected_components_from_adjacency, relative_component_poses,
        sort_edge_indices, transform_angle_error_degrees, transform_translation_error,
    },
};

pub(super) fn apply_provisional_promotion(
    node_count: usize,
    edges: &mut [MosaicEdge],
    config: EdgeAcceptanceConfig,
) {
    if !config.promote_provisional {
        return;
    }
    loop {
        let adjacency = accepted_adjacency(node_count, edges);
        let mut candidates: Vec<_> = edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| {
                edge.provisional
                    && !edge.accepted
                    && edge.inliers >= config.promote_min_inliers
                    && (edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
                        || edge.overlap_correlation >= config.promote_min_correlation)
                    && edge.inlier_spread >= config.promote_min_spread
                    && edge.geometry_score >= config.promote_min_geometry
                    && edge.neighbor_consistency >= config.promote_min_neighbor
            })
            .map(|(index, _)| index)
            .collect();
        sort_edge_indices(&mut candidates, edges);
        let promoted = candidates.into_iter().find_map(|index| {
            cycle_support(
                &adjacency,
                &edges[index],
                config.promote_angle_error_degrees,
                config.promote_translation_error,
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
}

pub(super) fn apply_component_expansion(
    node_count: usize,
    edges: &mut [MosaicEdge],
    config: EdgeAcceptanceConfig,
) {
    if !config.expand_components {
        return;
    }
    loop {
        let adjacency = accepted_adjacency(node_count, edges);
        let components: Vec<_> = connected_components_from_adjacency(&adjacency)
            .into_iter()
            .filter(|component| component.len() >= 2)
            .collect();
        let mut promoted = false;
        for component in components {
            let members: HashSet<_> = component.iter().copied().collect();
            let poses = relative_component_poses(&component, &adjacency);
            let mut grouped: HashMap<usize, Vec<Prediction>> = HashMap::new();
            for (edge_index, edge) in edges.iter().enumerate() {
                if !is_expansion_candidate(edge, config)
                    && !is_cluster_expansion_candidate(edge, config)
                {
                    continue;
                }
                let a_inside = members.contains(&edge.a);
                let b_inside = members.contains(&edge.b);
                if a_inside == b_inside {
                    continue;
                }
                let known = if a_inside { edge.a } else { edge.b };
                if let Some(known_pose) = poses[known]
                    && let Some((outside, pose)) = edge_candidate_pose(edge, known, known_pose)
                {
                    grouped.entry(outside).or_default().push(Prediction {
                        edge: edge_index,
                        pose,
                    });
                }
            }

            let mut candidates = Vec::new();
            for (outside, predictions) in grouped {
                let support = best_pose_support(&predictions, edges, config);
                let descriptor_only = predictions.iter().any(|prediction| {
                    edges[prediction.edge].evidence_kind == EdgeEvidenceKind::DescriptorOnly
                });
                let strong = support
                    .iter()
                    .filter(|prediction| {
                        edges[prediction.edge].inliers >= config.expand_strong_inliers
                    })
                    .count();
                let standard_support = support.len() >= config.expand_min_support
                    && strong >= config.expand_min_strong_support;
                let relaxed_support = support.len() >= config.expand_relaxed_min_support
                    && support
                        .iter()
                        .all(|prediction| relaxed_expansion_edge(&edges[prediction.edge], config));
                let cluster_support = support.len() >= config.expand_relaxed_min_support
                    && support
                        .iter()
                        .all(|prediction| cluster_expansion_edge(&edges[prediction.edge], config));
                let relaxed_group_support = predictions.len() >= config.expand_relaxed_min_support
                    && predictions
                        .iter()
                        .all(|prediction| relaxed_expansion_edge(&edges[prediction.edge], config));
                if standard_support
                    || (!descriptor_only
                        && (relaxed_support || cluster_support || relaxed_group_support))
                {
                    let selected = if standard_support || relaxed_support || cluster_support {
                        support.as_slice()
                    } else {
                        predictions.as_slice()
                    };
                    let score = selected
                        .iter()
                        .map(|prediction| {
                            let edge = &edges[prediction.edge];
                            edge.score - config.expand_spectral_weight * edge.average_spectral
                        })
                        .sum::<f64>();
                    candidates.push((score, outside, selected.to_vec()));
                }
            }
            candidates.sort_by(|left, right| right.0.total_cmp(&left.0));
            if let Some((_, _, support)) = candidates.into_iter().next() {
                let support_count = support.len();
                for prediction in support {
                    edges[prediction.edge].accepted = true;
                    edges[prediction.edge].expanded = true;
                    edges[prediction.edge].promotion_support = support_count;
                }
                promoted = true;
                break;
            }
        }
        if !promoted {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct Prediction {
    edge: usize,
    pose: SimilarityTransform,
}

fn is_expansion_candidate(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
    !edge.accepted
        && expansion_geometry_candidate(edge)
        && edge.inliers >= config.expand_min_inliers
        && edge.average_hamming <= config.expand_max_hamming
        && edge.average_spectral <= config.expand_max_spectral
        && edge.residual_rms <= config.expand_max_residual
        && edge.inlier_spread >= config.expand_min_spread
        && edge.geometry_score >= config.expand_min_geometry
        && edge.neighbor_consistency >= config.expand_min_neighbor
        && (edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
            || (edge.overlap_pixels >= config.ncc_min_pixels
                && edge.overlap_correlation >= config.expand_min_correlation)
            || relaxed_expansion_edge(edge, config))
}

fn relaxed_expansion_edge(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
    edge.average_hamming <= config.expand_relaxed_max_hamming
        && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
        && edge.geometry_score >= config.expand_relaxed_min_geometry
        && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor
}

fn cluster_expansion_edge(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
    edge.inliers >= config.expand_min_inliers
        && edge.average_hamming <= config.expand_relaxed_max_hamming
        && edge.residual_rms <= config.expand_cluster_max_residual
        && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
        && edge.geometry_score >= config.expand_relaxed_min_geometry
        && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor
}

fn is_cluster_expansion_candidate(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
    !edge.accepted
        && expansion_geometry_candidate(edge)
        && edge.average_spectral <= config.expand_max_spectral
        && edge.inlier_spread >= config.expand_min_spread
        && cluster_expansion_edge(edge, config)
}

fn best_pose_support(
    predictions: &[Prediction],
    edges: &[MosaicEdge],
    config: EdgeAcceptanceConfig,
) -> Vec<Prediction> {
    let mut best = Vec::new();
    for prediction in predictions {
        let cluster: Vec<_> = predictions
            .iter()
            .copied()
            .filter(|candidate| {
                transform_angle_error_degrees(prediction.pose, candidate.pose)
                    <= config.expand_angle_error_degrees
                    && transform_translation_error(prediction.pose, candidate.pose)
                        <= config.expand_translation_error
            })
            .collect();
        let cluster_score = support_score(&cluster, edges, config.expand_spectral_weight);
        let best_score = support_score(&best, edges, config.expand_spectral_weight);
        if cluster.len() > best.len()
            || (cluster.len() == best.len() && !cluster.is_empty() && cluster_score > best_score)
        {
            best = cluster;
        }
    }
    best
}

fn support_score(predictions: &[Prediction], edges: &[MosaicEdge], spectral_weight: f64) -> f64 {
    predictions
        .iter()
        .map(|prediction| {
            edges[prediction.edge].score - spectral_weight * edges[prediction.edge].average_spectral
        })
        .sum()
}

fn edge_candidate_pose(
    edge: &MosaicEdge,
    known: usize,
    known_pose: SimilarityTransform,
) -> Option<(usize, SimilarityTransform)> {
    if edge.a == known {
        Some((edge.b, known_pose.compose(edge.transform_ab.inverse())))
    } else if edge.b == known {
        Some((edge.a, known_pose.compose(edge.transform_ab)))
    } else {
        None
    }
}

pub(super) fn is_corroboration_candidate(edge: &MosaicEdge) -> bool {
    match edge.evidence_kind {
        EdgeEvidenceKind::DescriptorOnly => edge.descriptor_corroboration_candidate,
        EdgeEvidenceKind::ImageAssisted => edge.base_accepted,
    }
}

fn expansion_geometry_candidate(edge: &MosaicEdge) -> bool {
    match edge.evidence_kind {
        EdgeEvidenceKind::DescriptorOnly => edge.descriptor_corroboration_candidate,
        EdgeEvidenceKind::ImageAssisted => edge.descriptor_geometry_accepted,
    }
}
