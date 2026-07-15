use crate::{Feature, GrayImage, ImageDimensions, MatchConfig, SimilarityTransform};

/// Extracted patch evidence used for one pairwise edge measurement.
#[derive(Clone, Copy, Debug)]
pub struct PatchEvidence<'a> {
    pub index: usize,
    pub enhanced_image: &'a GrayImage,
    pub foreground: &'a GrayImage,
    pub features: &'a [Feature],
}

/// Descriptor observations available to descriptor-only stitching.
///
/// This deliberately contains no image or foreground data, so descriptor-only
/// callers cannot accidentally use source pixels while measuring an edge.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorEvidence<'a> {
    pub index: usize,
    pub dimensions: ImageDimensions,
    pub features: &'a [Feature],
}

/// Evidence family used to measure an edge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EdgeEvidenceKind {
    DescriptorOnly,
    ImageAssisted,
}

/// Pairwise edge measurement thresholds used by the current batch benchmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeMeasurementConfig {
    pub matching: MatchConfig,
    pub ransac_error: f64,
    pub min_inliers: usize,
    pub max_hamming: f64,
    pub max_residual: f64,
    pub min_spread: f64,
    pub min_geometry: f64,
    pub min_neighbor: f64,
    pub min_correlation: f64,
    pub expansion_min_inliers: usize,
    pub expansion_max_hamming: f64,
    pub expansion_max_spectral: f64,
    pub expansion_max_residual: f64,
    pub expansion_min_spread: f64,
    pub expansion_min_geometry: f64,
    pub expansion_min_neighbor: f64,
    pub ncc_step: usize,
    pub ncc_min_pixels: usize,
    pub ncc_weight: f64,
    pub max_orientation_rms_degrees: f64,
    pub max_pair_distance_rms: f64,
    pub corroboration_max_orientation_rms_degrees: f64,
    pub corroboration_max_pair_distance_rms: f64,
    pub relaxed_min_inliers: usize,
    pub relaxed_max_hamming: f64,
    pub relaxed_max_residual: f64,
    pub relaxed_min_overlap_ratio: f64,
    pub relaxed_min_correlation: f64,
    pub relaxed_min_geometry: f64,
    pub relaxed_min_neighbor: f64,
    pub relaxed_min_pixels: usize,
}

impl Default for EdgeMeasurementConfig {
    fn default() -> Self {
        Self {
            matching: MatchConfig {
                spectral_weight: 20.0,
                spectral_max_distance: 0.8,
                ..MatchConfig::default()
            },
            ransac_error: 8.0,
            min_inliers: 2,
            max_hamming: 40.0,
            max_residual: 4.5,
            min_spread: 8.0,
            min_geometry: 40.0,
            min_neighbor: 0.25,
            min_correlation: 0.60,
            expansion_min_inliers: 2,
            expansion_max_hamming: 64.0,
            expansion_max_spectral: 9_999.0,
            expansion_max_residual: 4.5,
            expansion_min_spread: 8.0,
            expansion_min_geometry: 40.0,
            expansion_min_neighbor: 0.25,
            ncc_step: 2,
            ncc_min_pixels: 20,
            ncc_weight: 50.0,
            max_orientation_rms_degrees: 3.0,
            max_pair_distance_rms: 1.25,
            corroboration_max_orientation_rms_degrees: 4.0,
            corroboration_max_pair_distance_rms: 1.4,
            relaxed_min_inliers: 2,
            relaxed_max_hamming: 12.0,
            relaxed_max_residual: 5.0,
            relaxed_min_overlap_ratio: 0.55,
            relaxed_min_correlation: 0.50,
            relaxed_min_geometry: 55.0,
            relaxed_min_neighbor: 0.50,
            relaxed_min_pixels: 200,
        }
    }
}

/// Pairwise patch evidence consumed by graph acceptance.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq)]
pub struct MosaicEdge {
    pub a: usize,
    pub b: usize,
    pub transform_ab: SimilarityTransform,
    pub inliers: usize,
    pub distinct_hypotheses: usize,
    pub second_best_inliers: usize,
    pub inlier_margin: usize,
    pub hypothesis_score_margin: f64,
    pub orientation_rms_degrees: f64,
    pub pair_distance_rms: f64,
    pub average_hamming: f64,
    pub average_spectral: f64,
    pub residual_rms: f64,
    pub inlier_spread: f64,
    pub overlap_ratio: f64,
    pub overlap_ncc: f64,
    pub overlap_correlation: f64,
    pub overlap_pixels: usize,
    pub neighbor_consistency: f64,
    pub neighbor_hits: usize,
    pub neighbor_total: usize,
    pub geometry_score: f64,
    pub score: f64,
    pub evidence_kind: EdgeEvidenceKind,
    pub descriptor_geometry_accepted: bool,
    pub descriptor_corroboration_candidate: bool,
    pub base_accepted: bool,
    pub accepted: bool,
    pub relaxed_accepted: bool,
    pub topology_anchor_confirmed: bool,
    pub provisional: bool,
    pub cycle_confirmed: bool,
    pub expanded: bool,
    pub probabilistic_promoted: bool,
    pub promotion_support: usize,
}

/// Graph policy defaults used by the current mosaic batch benchmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeAcceptanceConfig {
    pub base_min_inliers: usize,
    pub base_min_correlation: f64,
    pub base_low_inlier_max_inliers: usize,
    pub base_low_inlier_min_inlier_margin: usize,
    pub min_geometry: f64,
    pub min_neighbor: f64,
    pub cycle_confirm: bool,
    pub cycle_min_inliers: usize,
    pub cycle_min_geometry: f64,
    pub cycle_min_neighbor: f64,
    pub cycle_angle_error_degrees: f64,
    pub cycle_translation_error: f64,
    pub promote_provisional: bool,
    pub promote_min_inliers: usize,
    pub promote_min_correlation: f64,
    pub promote_min_spread: f64,
    pub promote_min_geometry: f64,
    pub promote_min_neighbor: f64,
    pub promote_angle_error_degrees: f64,
    pub promote_translation_error: f64,
    pub expand_components: bool,
    pub expand_min_support: usize,
    pub expand_min_inliers: usize,
    pub expand_strong_inliers: usize,
    pub expand_min_strong_support: usize,
    pub expand_min_spread: f64,
    pub expand_max_hamming: f64,
    pub expand_max_spectral: f64,
    pub expand_min_geometry: f64,
    pub expand_min_neighbor: f64,
    pub expand_min_correlation: f64,
    pub expand_max_residual: f64,
    pub expand_angle_error_degrees: f64,
    pub expand_translation_error: f64,
    pub expand_spectral_weight: f64,
    pub ncc_min_pixels: usize,
    pub expand_relaxed_min_support: usize,
    pub expand_relaxed_max_hamming: f64,
    pub expand_relaxed_min_overlap_ratio: f64,
    pub expand_relaxed_min_geometry: f64,
    pub expand_relaxed_min_neighbor: f64,
    pub expand_cluster_max_residual: f64,
}

impl Default for EdgeAcceptanceConfig {
    fn default() -> Self {
        Self {
            base_min_inliers: 3,
            base_min_correlation: 0.75,
            base_low_inlier_max_inliers: 4,
            base_low_inlier_min_inlier_margin: 2,
            min_geometry: 40.0,
            min_neighbor: 0.25,
            cycle_confirm: true,
            cycle_min_inliers: 2,
            cycle_min_geometry: 0.0,
            cycle_min_neighbor: 0.0,
            cycle_angle_error_degrees: 8.0,
            cycle_translation_error: 12.0,
            promote_provisional: true,
            promote_min_inliers: 2,
            promote_min_correlation: 0.60,
            promote_min_spread: 8.0,
            promote_min_geometry: 40.0,
            promote_min_neighbor: 0.25,
            promote_angle_error_degrees: 6.0,
            promote_translation_error: 8.0,
            expand_components: true,
            expand_min_support: 2,
            expand_min_inliers: 2,
            expand_strong_inliers: 3,
            expand_min_strong_support: 1,
            expand_min_spread: 8.0,
            expand_max_hamming: 64.0,
            expand_max_spectral: 9_999.0,
            expand_min_geometry: 40.0,
            expand_min_neighbor: 0.25,
            expand_min_correlation: 0.60,
            expand_max_residual: 4.5,
            expand_angle_error_degrees: 8.0,
            expand_translation_error: 12.0,
            expand_spectral_weight: 20.0,
            ncc_min_pixels: 20,
            expand_relaxed_min_support: 2,
            expand_relaxed_max_hamming: 14.0,
            expand_relaxed_min_overlap_ratio: 0.65,
            expand_relaxed_min_geometry: 55.0,
            expand_relaxed_min_neighbor: 0.50,
            expand_cluster_max_residual: 6.0,
        }
    }
}
