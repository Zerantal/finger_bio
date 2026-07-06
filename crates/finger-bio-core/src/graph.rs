//! Mosaic edge acceptance, cycle confirmation, expansion, and pose graphs.

#![allow(clippy::cast_precision_loss)]

use std::collections::{HashMap, HashSet, VecDeque};

mod measurement;
mod types;

pub use measurement::*;
pub use types::*;

use crate::{SimilarityTransform, angle_diff};

#[derive(Clone, Copy)]
struct Arc {
    neighbor: usize,
    transform: SimilarityTransform,
}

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

fn apply_provisional_promotion(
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

fn apply_component_expansion(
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

fn is_corroboration_candidate(edge: &MosaicEdge) -> bool {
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

fn accepted_adjacency(node_count: usize, edges: &[MosaicEdge]) -> Vec<Vec<Arc>> {
    let mut adjacency = vec![Vec::new(); node_count];
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    for edge in accepted {
        if edge.a < node_count && edge.b < node_count {
            adjacency[edge.a].push(Arc {
                neighbor: edge.b,
                transform: edge.transform_ab.inverse(),
            });
            adjacency[edge.b].push(Arc {
                neighbor: edge.a,
                transform: edge.transform_ab,
            });
        }
    }
    adjacency
}

#[must_use]
pub fn predicted_transform_between(
    node_count: usize,
    edges: &[MosaicEdge],
    start: usize,
    target: usize,
) -> Option<SimilarityTransform> {
    predicted_transform_between_adjacency(&accepted_adjacency(node_count, edges), start, target)
}

fn predicted_transform_between_adjacency(
    adjacency: &[Vec<Arc>],
    start: usize,
    target: usize,
) -> Option<SimilarityTransform> {
    predicted_transform_between_adjacency_with_depth(adjacency, start, target)
        .map(|(transform, _)| transform)
}

fn predicted_transform_between_adjacency_with_depth(
    adjacency: &[Vec<Arc>],
    start: usize,
    target: usize,
) -> Option<(SimilarityTransform, usize)> {
    if start >= adjacency.len() || target >= adjacency.len() {
        return None;
    }
    let mut queue = VecDeque::from([(start, SimilarityTransform::IDENTITY, 0)]);
    let mut seen = HashSet::from([start]);
    while let Some((current, start_to_current, depth)) = queue.pop_front() {
        if current == target {
            return Some((start_to_current, depth));
        }
        for arc in &adjacency[current] {
            if seen.insert(arc.neighbor) {
                queue.push_back((
                    arc.neighbor,
                    start_to_current.compose(arc.transform),
                    depth + 1,
                ));
            }
        }
    }
    None
}

fn relative_component_poses(
    component: &[usize],
    adjacency: &[Vec<Arc>],
) -> Vec<Option<SimilarityTransform>> {
    let mut poses = vec![None; adjacency.len()];
    let Some(&anchor) = component.first() else {
        return poses;
    };
    let members: HashSet<_> = component.iter().copied().collect();
    poses[anchor] = Some(SimilarityTransform::IDENTITY);
    let mut queue = VecDeque::from([anchor]);
    while let Some(current) = queue.pop_front() {
        for arc in &adjacency[current] {
            if members.contains(&arc.neighbor) && poses[arc.neighbor].is_none() {
                poses[arc.neighbor] = Some(poses[current].unwrap().compose(arc.transform));
                queue.push_back(arc.neighbor);
            }
        }
    }
    poses
}

/// Return accepted-edge components, largest first and then by smallest node ID.
#[must_use]
pub fn connected_components(node_count: usize, edges: &[MosaicEdge]) -> Vec<Vec<usize>> {
    connected_components_from_adjacency(&accepted_adjacency(node_count, edges))
}

fn connected_components_from_adjacency(adjacency: &[Vec<Arc>]) -> Vec<Vec<usize>> {
    let mut seen = HashSet::new();
    let mut components = Vec::new();
    for node in 0..adjacency.len() {
        if !seen.insert(node) {
            continue;
        }
        let mut queue = VecDeque::from([node]);
        let mut component = Vec::new();
        while let Some(current) = queue.pop_front() {
            component.push(current);
            for arc in &adjacency[current] {
                if seen.insert(arc.neighbor) {
                    queue.push_back(arc.neighbor);
                }
            }
        }
        component.sort_unstable();
        components.push(component);
    }
    components.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| left[0].cmp(&right[0]))
    });
    components
}

fn sort_edge_indices(indices: &mut [usize], edges: &[MosaicEdge]) {
    indices.sort_by(|left, right| edges[*right].score.total_cmp(&edges[*left].score));
}

#[must_use]
pub fn transform_angle_error_degrees(
    first: SimilarityTransform,
    second: SimilarityTransform,
) -> f64 {
    angle_diff(first.angle, second.angle).abs().to_degrees()
}

#[must_use]
pub fn transform_translation_error(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    (first.tx - second.tx).hypot(first.ty - second.ty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageDimensions;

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
