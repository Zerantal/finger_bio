use super::*;

pub(super) use finger_bio_core::{
    ExpansionPrediction, best_prediction_cluster, cluster_failure_reasons, cluster_score,
    edge_failure_reasons, mean_prediction_pose, predicted_outside_pose,
};

const COMPONENT_POSE_PROMOTE_MIN_CLUSTER: usize = 2;
const COMPONENT_POSE_PROMOTE_MIN_INLIERS: usize = 3;
const COMPONENT_POSE_PROMOTE_MAX_HAMMING: f64 = 16.0;
const COMPONENT_POSE_PROMOTE_MAX_RESIDUAL: f64 = 4.5;
const COMPONENT_POSE_PROMOTE_MIN_GEOMETRY: f64 = 55.0;
const COMPONENT_POSE_PROMOTE_MIN_NEIGHBOR: f64 = 0.50;
const COMPONENT_POSE_PROMOTE_MIN_RIDGE_FLOW_MATCHES: usize = 20;
const COMPONENT_POSE_PROMOTE_MIN_RIDGE_FLOW_WEIGHT: f64 = 8.0;
const COMPONENT_POSE_PROMOTE_MAX_RIDGE_FLOW_POSITION_ERROR: f64 = 3.0;
const COMPONENT_POSE_PROMOTE_MAX_RIDGE_FLOW_ANGLE_ERROR: f64 = 10.0;
const COMPONENT_BRIDGE_PROMOTE_MIN_CLUSTER: usize = 3;
const COMPONENT_BRIDGE_PROMOTE_MIN_RIDGE_FLOW_EDGES: usize = 2;
const COMPONENT_BRIDGE_PROMOTE_MAX_HAMMING: f64 = 32.0;
const COMPONENT_BRIDGE_PROMOTE_MAX_RESIDUAL: f64 = 6.0;
const COMPONENT_BRIDGE_PROMOTE_MIN_GEOMETRY: f64 = 55.0;
const COMPONENT_BRIDGE_PROMOTE_MIN_NEIGHBOR: f64 = 0.50;

pub(super) fn build_frame_poses(
    node_count: usize,
    edges: &[MosaicEdge],
) -> Vec<Option<SimilarityTransform>> {
    finger_bio_core::build_mosaic_poses(
        node_count,
        edges,
        finger_bio_core::PoseLayoutConfig::new(WIDTH as f64, 16.0),
    )
}

pub(super) fn frame_component_map(
    node_count: usize,
    edges: &[MosaicEdge],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    finger_bio_core::mosaic_component_map(node_count, edges)
}

pub(super) fn apply_component_pose_ridge_flow_promotion(
    frames: &[FrameInput],
    edges: &mut [MosaicEdge],
    config: EdgeAcceptanceConfig,
) {
    loop {
        let poses = build_frame_poses(frames.len(), edges);
        let (components, component_ids) = frame_component_map(frames.len(), edges);
        let mut best = None;
        for (component_index, component) in components.iter().enumerate() {
            if component.len() < 2 {
                continue;
            }
            let component_id = component_index + 1;
            for outside in 0..frames.len() {
                if component_ids[outside] == component_id {
                    continue;
                }
                let predictions = component_pose_predictions(
                    edges,
                    &poses,
                    &component_ids,
                    component_id,
                    outside,
                );
                let cluster = best_prediction_cluster(&predictions, config);
                if cluster.len() < COMPONENT_POSE_PROMOTE_MIN_CLUSTER {
                    continue;
                }
                let cluster_pose = mean_prediction_pose(&cluster);
                if let Some(candidate) = best_component_pose_promotion_candidate(
                    frames,
                    edges,
                    &poses,
                    &cluster,
                    cluster_pose,
                ) && best
                    .as_ref()
                    .is_none_or(|current: &ComponentPosePromotion| candidate.score > current.score)
                {
                    best = Some(candidate);
                }
            }
        }
        for source_component_index in 0..components.len() {
            if components[source_component_index].len() < 2 {
                continue;
            }
            let source_component_id = source_component_index + 1;
            for target_component_index in 0..components.len() {
                if source_component_index == target_component_index
                    || components[target_component_index].len() < 2
                {
                    continue;
                }
                let target_component_id = target_component_index + 1;
                let predictions = component_bridge_predictions(
                    edges,
                    &poses,
                    &component_ids,
                    source_component_id,
                    target_component_id,
                );
                let cluster = best_prediction_cluster(&predictions, config);
                if cluster.len() < COMPONENT_BRIDGE_PROMOTE_MIN_CLUSTER {
                    continue;
                }
                let component_delta = mean_prediction_pose(&cluster);
                if let Some(candidate) = best_component_bridge_promotion_candidate(
                    frames,
                    edges,
                    &poses,
                    &component_ids,
                    target_component_id,
                    &cluster,
                    component_delta,
                ) && best
                    .as_ref()
                    .is_none_or(|current: &ComponentPosePromotion| candidate.score > current.score)
                {
                    best = Some(candidate);
                }
            }
        }
        let Some(candidate) = best else {
            break;
        };
        let edge = &mut edges[candidate.edge_index];
        if edge.accepted {
            continue;
        }
        edge.transform_ab = candidate.transform_ab;
        edge.accepted = true;
        edge.provisional = true;
        edge.expanded = true;
        edge.promotion_support = candidate.cluster_support;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ComponentPosePromotion {
    edge_index: usize,
    transform_ab: SimilarityTransform,
    cluster_support: usize,
    score: f64,
}

fn component_pose_predictions(
    edges: &[MosaicEdge],
    poses: &[Option<SimilarityTransform>],
    component_ids: &[usize],
    component_id: usize,
    outside: usize,
) -> Vec<ExpansionPrediction> {
    let mut predictions = Vec::new();
    for (edge_index, edge) in edges.iter().enumerate() {
        if edge.accepted || !component_pose_support_edge(edge) {
            continue;
        }
        let a_inside = component_ids[edge.a] == component_id;
        let b_inside = component_ids[edge.b] == component_id;
        if a_inside == b_inside {
            continue;
        }
        let known = if a_inside { edge.a } else { edge.b };
        let target = if a_inside { edge.b } else { edge.a };
        if target != outside {
            continue;
        }
        if let Some(known_pose) = poses[known]
            && let Some(pose) = predicted_outside_pose(edge, known, known_pose)
        {
            predictions.push(ExpansionPrediction {
                edge_index,
                known,
                outside,
                pose,
            });
        }
    }
    predictions
}

fn component_bridge_predictions(
    edges: &[MosaicEdge],
    poses: &[Option<SimilarityTransform>],
    component_ids: &[usize],
    source_component_id: usize,
    target_component_id: usize,
) -> Vec<ExpansionPrediction> {
    let mut predictions = Vec::new();
    for (edge_index, edge) in edges.iter().enumerate() {
        if edge.accepted || !component_bridge_support_edge(edge) {
            continue;
        }
        let a_source = component_ids[edge.a] == source_component_id;
        let b_source = component_ids[edge.b] == source_component_id;
        let a_target = component_ids[edge.a] == target_component_id;
        let b_target = component_ids[edge.b] == target_component_id;
        let Some((source, target, predicted_target_pose)) = (if a_source && b_target {
            poses[edge.a].map(|source_pose| {
                (
                    edge.a,
                    edge.b,
                    source_pose.compose(edge.transform_ab.inverse()),
                )
            })
        } else if b_source && a_target {
            poses[edge.b]
                .map(|source_pose| (edge.b, edge.a, source_pose.compose(edge.transform_ab)))
        } else {
            None
        }) else {
            continue;
        };
        let Some(current_target_pose) = poses[target] else {
            continue;
        };
        predictions.push(ExpansionPrediction {
            edge_index,
            known: source,
            outside: target,
            pose: predicted_target_pose.compose(current_target_pose.inverse()),
        });
    }
    predictions
}

fn component_pose_support_edge(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && !edge.accepted
        && edge.inliers >= 1
        && edge.average_hamming <= COMPONENT_BRIDGE_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= COMPONENT_BRIDGE_PROMOTE_MAX_RESIDUAL
        && edge.geometry_score >= 35.0
        && edge.neighbor_consistency >= 0.0
}

fn component_bridge_support_edge(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && !edge.accepted
        && edge.inliers >= 2
        && edge.average_hamming <= COMPONENT_BRIDGE_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= COMPONENT_BRIDGE_PROMOTE_MAX_RESIDUAL
        && edge.geometry_score >= COMPONENT_BRIDGE_PROMOTE_MIN_GEOMETRY
        && edge.neighbor_consistency >= COMPONENT_BRIDGE_PROMOTE_MIN_NEIGHBOR
}

fn best_component_pose_promotion_candidate(
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    poses: &[Option<SimilarityTransform>],
    cluster: &[ExpansionPrediction],
    cluster_pose: SimilarityTransform,
) -> Option<ComponentPosePromotion> {
    cluster
        .iter()
        .filter_map(|prediction| {
            let edge = &edges[prediction.edge_index];
            if !component_pose_promotable_edge(edge) {
                return None;
            }
            let known_pose = poses[prediction.known]?;
            let transform_ab =
                transform_ab_for_cluster_pose(edge, prediction.known, known_pose, cluster_pose)?;
            let first = ridge_course_vectors(&frames[edge.a]);
            let second = ridge_course_vectors(&frames[edge.b]);
            let ridge_flow = ridge_flow_summary(&first, &second, transform_ab);
            if !ridge_flow_promotes(&ridge_flow) {
                return None;
            }
            Some(ComponentPosePromotion {
                edge_index: prediction.edge_index,
                transform_ab,
                cluster_support: cluster.len(),
                score: ridge_flow.weighted_support * 100.0 + edge.score,
            })
        })
        .max_by(|left, right| left.score.total_cmp(&right.score))
}

fn best_component_bridge_promotion_candidate(
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    poses: &[Option<SimilarityTransform>],
    component_ids: &[usize],
    target_component_id: usize,
    cluster: &[ExpansionPrediction],
    component_delta: SimilarityTransform,
) -> Option<ComponentPosePromotion> {
    let candidates: Vec<_> = cluster
        .iter()
        .filter_map(|prediction| {
            let edge = &edges[prediction.edge_index];
            if !component_bridge_support_edge(edge) {
                return None;
            }
            let transform_ab = transform_ab_for_component_bridge(
                edge,
                poses,
                component_ids,
                target_component_id,
                component_delta,
            )?;
            let first = ridge_course_vectors(&frames[edge.a]);
            let second = ridge_course_vectors(&frames[edge.b]);
            let ridge_flow = ridge_flow_summary(&first, &second, transform_ab);
            if !ridge_flow_promotes(&ridge_flow) {
                return None;
            }
            Some(ComponentPosePromotion {
                edge_index: prediction.edge_index,
                transform_ab,
                cluster_support: cluster.len(),
                score: ridge_flow.weighted_support * 100.0
                    + edge.score
                    + f64::from(edge.inliers as u32) * 25.0,
            })
        })
        .collect();
    if candidates.len() < COMPONENT_BRIDGE_PROMOTE_MIN_RIDGE_FLOW_EDGES {
        return None;
    }
    candidates
        .into_iter()
        .max_by(|left, right| left.score.total_cmp(&right.score))
}

fn component_pose_promotable_edge(edge: &MosaicEdge) -> bool {
    edge.inliers >= COMPONENT_POSE_PROMOTE_MIN_INLIERS
        && edge.average_hamming <= COMPONENT_POSE_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= COMPONENT_POSE_PROMOTE_MAX_RESIDUAL
        && edge.geometry_score >= COMPONENT_POSE_PROMOTE_MIN_GEOMETRY
        && edge.neighbor_consistency >= COMPONENT_POSE_PROMOTE_MIN_NEIGHBOR
}

fn transform_ab_for_cluster_pose(
    edge: &MosaicEdge,
    known: usize,
    known_pose: SimilarityTransform,
    outside_pose: SimilarityTransform,
) -> Option<SimilarityTransform> {
    if edge.a == known {
        Some(known_pose.inverse().compose(outside_pose).inverse())
    } else if edge.b == known {
        Some(known_pose.inverse().compose(outside_pose))
    } else {
        None
    }
}

fn transform_ab_for_component_bridge(
    edge: &MosaicEdge,
    poses: &[Option<SimilarityTransform>],
    component_ids: &[usize],
    target_component_id: usize,
    component_delta: SimilarityTransform,
) -> Option<SimilarityTransform> {
    let mut pose_a = poses[edge.a]?;
    let mut pose_b = poses[edge.b]?;
    if component_ids[edge.a] == target_component_id {
        pose_a = component_delta.compose(pose_a);
    }
    if component_ids[edge.b] == target_component_id {
        pose_b = component_delta.compose(pose_b);
    }
    Some(pose_b.inverse().compose(pose_a))
}

fn ridge_flow_promotes(summary: &RidgeFlowSummary) -> bool {
    summary.matches >= COMPONENT_POSE_PROMOTE_MIN_RIDGE_FLOW_MATCHES
        && summary.weighted_support >= COMPONENT_POSE_PROMOTE_MIN_RIDGE_FLOW_WEIGHT
        && summary.mean_position_error <= COMPONENT_POSE_PROMOTE_MAX_RIDGE_FLOW_POSITION_ERROR
        && summary.mean_angle_error_degrees <= COMPONENT_POSE_PROMOTE_MAX_RIDGE_FLOW_ANGLE_ERROR
}
