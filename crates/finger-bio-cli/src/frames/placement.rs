use std::collections::VecDeque;

use super::*;

#[derive(Clone, Copy)]
pub(super) struct ExpansionPrediction {
    pub(super) edge_index: usize,
    pub(super) known: usize,
    pub(super) outside: usize,
    pub(super) pose: SimilarityTransform,
}

pub(super) fn build_frame_poses(
    node_count: usize,
    edges: &[MosaicEdge],
) -> Vec<Option<SimilarityTransform>> {
    let mut adjacency = vec![Vec::new(); node_count];
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    for edge in accepted {
        adjacency[edge.a].push((edge.b, edge.transform_ab.inverse()));
        adjacency[edge.b].push((edge.a, edge.transform_ab));
    }
    let components = connected_components(node_count, edges);
    let mut poses = vec![None; node_count];
    let mut x_cursor = 0.0;
    for component in components
        .into_iter()
        .filter(|component| component.len() >= 2)
    {
        let anchor = *component
            .iter()
            .max_by_key(|node| adjacency[**node].len())
            .unwrap();
        poses[anchor] = Some(SimilarityTransform {
            angle: 0.0,
            tx: x_cursor,
            ty: 0.0,
        });
        let mut queue = VecDeque::from([anchor]);
        while let Some(current) = queue.pop_front() {
            for (neighbor, transform) in &adjacency[current] {
                if poses[*neighbor].is_none() {
                    poses[*neighbor] = Some(poses[current].unwrap().compose(*transform));
                    queue.push_back(*neighbor);
                }
            }
        }
        let min_x = component
            .iter()
            .filter_map(|index| poses[*index].map(|pose| pose.tx))
            .fold(f64::INFINITY, f64::min);
        let max_x = component
            .iter()
            .filter_map(|index| poses[*index].map(|pose| pose.tx + WIDTH as f64))
            .fold(f64::NEG_INFINITY, f64::max);
        let shift = x_cursor - min_x;
        for index in &component {
            if let Some(mut pose) = poses[*index] {
                pose.tx += shift;
                poses[*index] = Some(pose);
            }
        }
        x_cursor += (max_x - min_x).max(WIDTH as f64) + 16.0;
    }
    poses
}

pub(super) fn frame_component_map(
    node_count: usize,
    edges: &[MosaicEdge],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let components = connected_components(node_count, edges);
    let mut ids = vec![0; node_count];
    for (component_index, component) in components.iter().enumerate() {
        for node in component {
            ids[*node] = component_index + 1;
        }
    }
    (components, ids)
}

pub(super) fn predicted_outside_pose(
    edge: &MosaicEdge,
    known: usize,
    known_pose: SimilarityTransform,
) -> Option<SimilarityTransform> {
    if edge.a == known {
        Some(known_pose.compose(edge.transform_ab.inverse()))
    } else if edge.b == known {
        Some(known_pose.compose(edge.transform_ab))
    } else {
        None
    }
}

pub(super) fn best_prediction_cluster(
    predictions: &[ExpansionPrediction],
    config: EdgeAcceptanceConfig,
) -> Vec<ExpansionPrediction> {
    let mut best = Vec::new();
    for prediction in predictions {
        let cluster: Vec<_> = predictions
            .iter()
            .copied()
            .filter(|candidate| {
                angle_error_degrees(prediction.pose, candidate.pose)
                    <= config.expand_angle_error_degrees
                    && translation_error(prediction.pose, candidate.pose)
                        <= config.expand_translation_error
            })
            .collect();
        if cluster.len() > best.len() {
            best = cluster;
        }
    }
    best
}

pub(super) fn cluster_score(predictions: &[ExpansionPrediction], edges: &[MosaicEdge]) -> f64 {
    predictions
        .iter()
        .map(|prediction| edges[prediction.edge_index].score)
        .sum()
}

pub(super) fn mean_prediction_pose(predictions: &[ExpansionPrediction]) -> SimilarityTransform {
    if predictions.is_empty() {
        return SimilarityTransform::default();
    }
    let mean_angle = predictions
        .iter()
        .map(|prediction| prediction.pose.angle)
        .sum::<f64>()
        / predictions.len() as f64;
    let mean_tx = predictions
        .iter()
        .map(|prediction| prediction.pose.tx)
        .sum::<f64>()
        / predictions.len() as f64;
    let mean_ty = predictions
        .iter()
        .map(|prediction| prediction.pose.ty)
        .sum::<f64>()
        / predictions.len() as f64;
    SimilarityTransform {
        angle: mean_angle,
        tx: mean_tx,
        ty: mean_ty,
    }
}

fn angle_error_degrees(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    (first.angle - second.angle).abs().to_degrees()
}

fn translation_error(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    (first.tx - second.tx).hypot(first.ty - second.ty)
}

pub(super) fn edge_failure_reasons(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> String {
    let mut reasons = Vec::new();
    if edge.accepted {
        return "accepted".to_owned();
    }
    if edge.inliers < config.base_min_inliers && !edge.relaxed_accepted {
        reasons.push(format!("base_inliers<{}", config.base_min_inliers));
    }
    if edge.overlap_correlation < config.base_min_correlation && !edge.relaxed_accepted {
        reasons.push(format!("base_corr<{:.2}", config.base_min_correlation));
    }
    if edge.inliers < config.expand_min_inliers {
        reasons.push(format!("expand_inliers<{}", config.expand_min_inliers));
    }
    if edge.inlier_spread < config.expand_min_spread {
        reasons.push(format!("spread<{:.1}", config.expand_min_spread));
    }
    if edge.average_hamming > config.expand_max_hamming {
        reasons.push(format!("hamming>{:.1}", config.expand_max_hamming));
    }
    if edge.average_spectral > config.expand_max_spectral {
        reasons.push(format!("spectral>{:.1}", config.expand_max_spectral));
    }
    if edge.residual_rms > config.expand_max_residual {
        reasons.push(format!("residual>{:.1}", config.expand_max_residual));
    }
    if edge.geometry_score < config.expand_min_geometry {
        reasons.push(format!("geometry<{:.1}", config.expand_min_geometry));
    }
    if edge.neighbor_consistency < config.expand_min_neighbor {
        reasons.push(format!("neighbor<{:.2}", config.expand_min_neighbor));
    }
    if edge.overlap_pixels < config.ncc_min_pixels
        && !(edge.average_hamming <= config.expand_relaxed_max_hamming
            && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
            && edge.geometry_score >= config.expand_relaxed_min_geometry
            && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor)
    {
        reasons.push(format!("ncc_pixels<{}", config.ncc_min_pixels));
    }
    if edge.overlap_correlation < config.expand_min_correlation
        && !(edge.average_hamming <= config.expand_relaxed_max_hamming
            && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
            && edge.geometry_score >= config.expand_relaxed_min_geometry
            && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor)
    {
        reasons.push(format!("expand_corr<{:.2}", config.expand_min_correlation));
    }
    if reasons.is_empty() {
        "cluster_support_or_pose".to_owned()
    } else {
        reasons.join("|")
    }
}

pub(super) fn cluster_failure_reasons(
    cluster: &[ExpansionPrediction],
    edges: &[MosaicEdge],
    config: EdgeAcceptanceConfig,
) -> String {
    if cluster.is_empty() {
        return "empty_cluster".to_owned();
    }
    let strong = cluster
        .iter()
        .filter(|prediction| edges[prediction.edge_index].inliers >= config.expand_strong_inliers)
        .count();
    let relaxed_all = cluster.iter().all(|prediction| {
        let edge = &edges[prediction.edge_index];
        edge.average_hamming <= config.expand_relaxed_max_hamming
            && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
            && edge.geometry_score >= config.expand_relaxed_min_geometry
            && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor
    });
    let mut reasons = Vec::new();
    if cluster.len() < config.expand_min_support
        && cluster.len() < config.expand_relaxed_min_support
    {
        reasons.push(format!(
            "support<{}",
            config
                .expand_min_support
                .min(config.expand_relaxed_min_support)
        ));
    }
    if strong < config.expand_min_strong_support && !relaxed_all {
        reasons.push(format!(
            "strong_support<{}",
            config.expand_min_strong_support
        ));
    }
    if reasons.is_empty() {
        "promotion_logic_or_pose_cluster".to_owned()
    } else {
        reasons.join("|")
    }
}
