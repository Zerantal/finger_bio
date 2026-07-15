//! Core biometric image and matching algorithms.
//!
//! Migration step 1 intentionally contains only shared domain types and frozen
//! compatibility constants. Algorithm ports replace the Python reference
//! implementation incrementally while preserving the fixture behavior.

pub mod edge_evidence;
pub mod features;
pub mod graph;
pub mod image;
pub mod image_sampling;
pub mod matching;
pub mod placement;
pub mod preprocess;
pub mod ridge_map;
pub mod ridgemap_topology;
pub mod topology_match;
pub mod verification;

pub use edge_evidence::{
    EdgeEvidenceContext, EdgeEvidenceScore, EdgeEvidenceVector, EdgeProbabilityModel,
    HAND_TUNED_EDGE_PROBABILITY_MODEL, apply_probabilistic_promotion,
};
pub use features::{
    BinaryDescriptor, DescriptorMode, Feature, FeatureConfig, FeatureError, FeatureExtraction,
    ForegroundConfig, RidgeEndpointClass, RidgeTopologyEndpoint, RidgeTopologyEvent,
    RidgeTopologyKind, SoftTopologyEvent, SoftTopologyKind, TopologyExtraction,
    TopologyJunctionRejection, TopologyJunctionRejectionReason, TopologyPolarity,
    TopologyThinningAlgorithm, extract_features,
};
pub use graph::{
    DescriptorEvidence, EdgeAcceptanceConfig, EdgeEvidenceKind, EdgeMeasurementConfig, MosaicEdge,
    PatchEvidence, apply_edge_acceptance, connected_components, measure_descriptor_edge,
    measure_mosaic_edge, predicted_transform_between, transform_angle_error_degrees,
    transform_translation_error,
};
pub use image::{GrayImage, ImageError};
pub use image_sampling::{
    clamp_u8, sample_bilinear_checked, sample_bilinear_clamped, sample_bilinear_or,
    sample_bilinear_u8_checked,
};
pub use matching::{
    FeatureMatch, MatchConfig, NeighborConsistency, OverlapCorrelation, RansacHypothesis,
    RansacResult, SimilarityTransform, angle_diff, axial_angle_delta, edge_geometry_score,
    feature_spread, image_overlap_ncc, image_overlap_ncc_masked, match_features,
    neighbor_consistency, patch_overlap_ratio, ransac_similarity, spectral_distance,
    transform_residuals,
};
pub use placement::{
    ExpansionPrediction, PoseLayoutConfig, best_prediction_cluster, build_mosaic_poses,
    cluster_failure_reasons, cluster_score, edge_failure_reasons, mean_prediction_pose,
    mosaic_component_map, predicted_outside_pose,
};
pub use preprocess::{
    GaborConfig, GaborKernel, GradientField, OrientationField, PreprocessError, ScalarField,
    apply_confidence, foreground_confidence, ridge_foreground_confidence,
};
pub use ridge_map::{
    RidgeBoundarySide, RidgeCourse, RidgeCourseEvidence, RidgeCourseId, RidgeCourseKind,
    RidgeCourseTangent, RidgeMap, RidgeNode, RidgeNodeId, RidgeNodeKind, RidgePoint,
    RidgeTopologyRole,
};
pub use ridgemap_topology::{
    RidgeMapTopologyDiagnostic, RidgeMapTopologyDiagnosticReason, RidgeMapTopologyDiagnosticStatus,
    ridgemap_derived_endpoints, ridgemap_derived_soft_topology, ridgemap_derived_topology,
    ridgemap_topology_diagnostics,
};
pub use topology_match::{
    AnchorDescriptorMatch, AnchorDescriptorSupport, EndpointTopologyMatch, EndpointTopologySupport,
    RidgeFlowCell, SoftHardTopologyMatch, SoftHardTopologySupport, SoftTopologyMatch,
    SoftTopologySupport, TopologyAnchorDescriptor, TopologyAnchorKind, TopologyEventSupport,
    TopologyHypothesisStats, TopologyPatchEvidence, TopologyPromotionCandidate,
    TopologyPromotionConfig, apply_combined_topology_promotion, apply_topology_promotion_candidate,
    average_hamming_distance, average_spectral_distance,
    best_combined_topology_promotion_candidate, circular_direction_error,
    combined_topology_promotion_candidate_gate, combined_topology_promotion_descriptor_gate,
    combined_topology_support_promotes, direction_set_error, endpoint_topology_transform_support,
    soft_hard_bifurcation_transform_support, soft_topology_transform_support,
    topology_anchor_descriptors, topology_anchor_kind_name, topology_anchor_sample_position,
    topology_anchor_transform_support, topology_anchors_by_patch,
    topology_combined_weighted_support, topology_event_anchor, topology_gap_lengths_compatible,
    topology_hypothesis_stats, topology_transform_support, topology_weighted_support,
};
pub use verification::{
    DescriptorRarity, VerificationPolicy, VerificationRarityEvidence, best_probe_pose_support,
    descriptor_rarity_weight, verification_rarity_evidence,
};

/// Dimensions of an 8-bit grayscale fingerprint image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageDimensions {
    pub width: usize,
    pub height: usize,
}

impl ImageDimensions {
    #[must_use]
    pub const fn pixel_count(self) -> usize {
        self.width * self.height
    }

    #[must_use]
    pub const fn checked_pixel_count(self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }
}

/// Current FT9201 sensor image dimensions.
pub const FT9201_IMAGE_DIMENSIONS: ImageDimensions = ImageDimensions {
    width: 64,
    height: 80,
};

/// Validation thresholds frozen from the Python reference implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompatibilityThresholds {
    pub candidate_min_inliers: usize,
    pub direct_min_inliers: usize,
    pub candidate_min_correlation: f64,
    pub direct_min_correlation: f64,
    pub min_inlier_spread: f64,
    pub audit_max_angle_degrees: f64,
    pub audit_max_translation_pixels: f64,
}

pub const PYTHON_REFERENCE_THRESHOLDS: CompatibilityThresholds = CompatibilityThresholds {
    candidate_min_inliers: 2,
    direct_min_inliers: 3,
    candidate_min_correlation: 0.65,
    direct_min_correlation: 0.75,
    min_inlier_spread: 8.0,
    audit_max_angle_degrees: 5.0,
    audit_max_translation_pixels: 8.0,
};

const _: () = {
    assert!(
        PYTHON_REFERENCE_THRESHOLDS.candidate_min_inliers
            < PYTHON_REFERENCE_THRESHOLDS.direct_min_inliers
    );
    assert!(
        PYTHON_REFERENCE_THRESHOLDS.candidate_min_correlation
            < PYTHON_REFERENCE_THRESHOLDS.direct_min_correlation
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ft9201_dimensions_have_expected_pixel_count() {
        assert_eq!(FT9201_IMAGE_DIMENSIONS.pixel_count(), 5_120);
    }

    #[test]
    fn compatibility_fixture_is_embedded_and_versioned() {
        let fixture = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/compatibility/fvc2002-db3b-provisional/fixture.toml"
        ));
        assert!(fixture.contains("schema_version = 1"));
        assert!(fixture.contains("python_reference"));
    }
}
