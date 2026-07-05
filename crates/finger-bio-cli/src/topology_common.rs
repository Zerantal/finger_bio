use finger_bio_core::{
    TopologyAnchorDescriptor, TopologyPatchEvidence, TopologyPromotionConfig,
    topology_anchor_descriptors, topology_anchors_by_patch,
};

pub(crate) fn topology_promotion_config() -> TopologyPromotionConfig {
    TopologyPromotionConfig::default()
}

pub(crate) fn topology_anchor_descriptors_for(
    evidence: &[TopologyPatchEvidence<'_>],
) -> Vec<TopologyAnchorDescriptor> {
    topology_anchor_descriptors(evidence, topology_promotion_config())
}

pub(crate) fn topology_anchors_by_item(
    count: usize,
    descriptors: &[TopologyAnchorDescriptor],
) -> Vec<Vec<TopologyAnchorDescriptor>> {
    topology_anchors_by_patch(count, descriptors)
}
