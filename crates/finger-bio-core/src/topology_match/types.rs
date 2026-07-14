use crate::{
    Feature, GrayImage, ImageDimensions, RidgeEndpointClass, RidgeTopologyEndpoint,
    RidgeTopologyEvent, SimilarityTransform, SoftTopologyEvent,
};

/// Topology and descriptor evidence for one frame/patch.
#[derive(Clone, Copy, Debug)]
pub struct TopologyPatchEvidence<'a> {
    pub index: usize,
    pub dimensions: ImageDimensions,
    pub features: &'a [Feature],
    pub topology_binary: &'a GrayImage,
    pub topology_events: &'a [RidgeTopologyEvent],
    pub topology_soft: &'a [SoftTopologyEvent],
    pub topology_endpoints: &'a [RidgeTopologyEndpoint],
    pub topology_orientation: &'a [f64],
    pub topology_coherence: &'a [f64],
}

/// Tunable thresholds for topology-anchored scoring and promotion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopologyPromotionConfig {
    pub anchor_descriptor_spacing: f64,
    pub anchor_descriptor_radius: f64,
    pub anchor_combined_support_weight: f64,
    pub soft_hard_combined_support_weight: f64,
    pub min_combined_support: f64,
    pub min_anchor_support: f64,
    pub min_hard_support: usize,
    pub max_hamming: f64,
    pub max_residual: f64,
    pub max_orientation_rms_degrees: f64,
    pub max_pair_distance_rms: f64,
    pub min_inliers: usize,
    pub hard_max_position_error: f64,
    pub endpoint_max_position_error: f64,
    pub endpoint_max_direction_error: f64,
    pub anchor_max_position_error: f64,
    pub anchor_max_direction_error: f64,
    pub anchor_max_descriptor_distance: f64,
}

impl Default for TopologyPromotionConfig {
    fn default() -> Self {
        Self {
            anchor_descriptor_spacing: 8.0,
            anchor_descriptor_radius: 96.0,
            anchor_combined_support_weight: 3.0,
            soft_hard_combined_support_weight: 2.0,
            min_combined_support: 4.0,
            min_anchor_support: 0.15,
            min_hard_support: 2,
            max_hamming: 40.0,
            max_residual: 8.0,
            max_orientation_rms_degrees: 4.0,
            max_pair_distance_rms: 3.5,
            min_inliers: 3,
            hard_max_position_error: 5.0,
            endpoint_max_position_error: 5.0,
            endpoint_max_direction_error: 35.0_f64.to_radians(),
            anchor_max_position_error: 6.0,
            anchor_max_direction_error: 45.0_f64.to_radians(),
            anchor_max_descriptor_distance: 35.0_f64.to_radians(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TopologyAnchorKind {
    Ending,
    Bifurcation,
}

#[derive(Clone, Debug)]
pub struct TopologyAnchorDescriptor {
    pub frame: usize,
    pub anchor_index: usize,
    pub kind: TopologyAnchorKind,
    pub x: f64,
    pub y: f64,
    pub reference_direction: f64,
    pub confidence: f64,
    pub branch_directions: Vec<f64>,
    pub cells: Vec<RidgeFlowCell>,
}

#[derive(Clone, Copy, Debug)]
pub struct RidgeFlowCell {
    pub dx: f64,
    pub dy: f64,
    pub relative_orientation: f64,
    pub coherence: f64,
    pub valid: bool,
}

#[derive(Clone, Debug, Default)]
pub struct AnchorDescriptorSupport {
    pub matches: Vec<AnchorDescriptorMatch>,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub mean_descriptor_distance_degrees: f64,
    pub weighted_support: f64,
}

#[derive(Clone, Debug)]
pub struct AnchorDescriptorMatch {
    pub first: usize,
    pub second: usize,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub descriptor_distance_degrees: f64,
    pub shared_cells: usize,
    pub score: f64,
}

#[derive(Clone, Debug, Default)]
pub struct EndpointTopologySupport {
    pub ordinary_support: usize,
    pub border_matches: usize,
    pub uncertain_matches: usize,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub matches: Vec<EndpointTopologyMatch>,
}

#[derive(Clone, Debug)]
pub struct EndpointTopologyMatch {
    pub first: usize,
    pub second: usize,
    pub class: RidgeEndpointClass,
    pub hard_support: bool,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub score: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TopologyEventSupport {
    pub ending: usize,
    pub bifurcation: usize,
    pub gap: usize,
    pub mean_position_error: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SoftTopologySupport {
    pub anchor_support: usize,
    pub geometry_support: usize,
    pub continuation_support: usize,
    pub junction_support: usize,
    pub weighted_support: f64,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub matches: Vec<SoftTopologyMatch>,
}

#[derive(Clone, Debug)]
pub struct SoftTopologyMatch {
    pub first: usize,
    pub second: usize,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub length_error: f64,
    pub score: f64,
    pub geometry_consistent: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SoftHardTopologySupport {
    pub bifurcation_support: usize,
    pub geometry_support: usize,
    pub weighted_support: f64,
    pub mean_position_error: f64,
    pub mean_direction_error_degrees: f64,
    pub matches: Vec<SoftHardTopologyMatch>,
}

#[derive(Clone, Debug)]
pub struct SoftHardTopologyMatch {
    pub soft_first: bool,
    pub soft_index: usize,
    pub hard_index: usize,
    pub position_error: f64,
    pub direction_error_degrees: f64,
    pub score: f64,
    pub geometry_consistent: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TopologyHypothesisStats {
    pub topology_support: usize,
    pub topology_weighted_support: usize,
    pub topology_combined_weighted_support: f64,
    pub ending_support: usize,
    pub bifurcation_support: usize,
    pub gap_support: usize,
    pub ordinary_endpoint_support: usize,
    pub border_endpoint_matches: usize,
    pub uncertain_endpoint_matches: usize,
    pub mean_topology_error: f64,
    pub mean_endpoint_position_error: f64,
    pub mean_endpoint_direction_error_degrees: f64,
    pub anchor_descriptor_matches: usize,
    pub anchor_descriptor_weighted_support: f64,
    pub mean_anchor_descriptor_position_error: f64,
    pub mean_anchor_descriptor_direction_error_degrees: f64,
    pub mean_anchor_descriptor_distance_degrees: f64,
    pub soft_hard_bifurcation_support: usize,
    pub soft_hard_weighted_support: f64,
    pub mean_soft_hard_position_error: f64,
    pub mean_soft_hard_direction_error_degrees: f64,
}

#[derive(Clone, Debug)]
pub struct TopologyPromotionCandidate {
    pub transform: SimilarityTransform,
    pub stats: TopologyHypothesisStats,
    pub inliers: usize,
    pub average_hamming: f64,
    pub average_spectral: f64,
    pub residual_rms: f64,
    pub inlier_spread: f64,
    pub orientation_rms_degrees: f64,
    pub pair_distance_rms: f64,
    pub overlap_ratio: f64,
    pub neighbor_consistency: f64,
    pub neighbor_hits: usize,
    pub neighbor_total: usize,
    pub geometry_score: f64,
    pub score: f64,
}
