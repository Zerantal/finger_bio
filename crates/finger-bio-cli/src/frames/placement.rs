use super::*;

pub(super) use finger_bio_core::{
    ExpansionPrediction, best_prediction_cluster, cluster_failure_reasons, cluster_score,
    edge_failure_reasons, mean_prediction_pose, predicted_outside_pose,
};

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
