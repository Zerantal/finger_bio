use crate::{
    Feature, GrayImage, ImageDimensions, OverlapCorrelation, edge_geometry_score, feature_spread,
    image_overlap_ncc_masked, match_features, neighbor_consistency, patch_overlap_ratio,
    ransac_similarity, spectral_distance, transform_residuals,
};

use super::{
    DescriptorEvidence, EdgeEvidenceKind, EdgeMeasurementConfig, MosaicEdge, PatchEvidence,
};

/// Measure all descriptor, geometry, and image-correlation evidence for a patch pair.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn measure_mosaic_edge(
    first: PatchEvidence<'_>,
    second: PatchEvidence<'_>,
    config: EdgeMeasurementConfig,
) -> MosaicEdge {
    measure_edge(
        EdgeInputs {
            index: first.index,
            dimensions: first.enhanced_image.dimensions(),
            features: first.features,
            image: Some((first.enhanced_image, first.foreground)),
        },
        EdgeInputs {
            index: second.index,
            dimensions: second.enhanced_image.dimensions(),
            features: second.features,
            image: Some((second.enhanced_image, second.foreground)),
        },
        config,
    )
}

/// Measure descriptor and feature-geometry evidence without access to images.
#[must_use]
pub fn measure_descriptor_edge(
    first: DescriptorEvidence<'_>,
    second: DescriptorEvidence<'_>,
    config: EdgeMeasurementConfig,
) -> MosaicEdge {
    measure_edge(
        EdgeInputs {
            index: first.index,
            dimensions: first.dimensions,
            features: first.features,
            image: None,
        },
        EdgeInputs {
            index: second.index,
            dimensions: second.dimensions,
            features: second.features,
            image: None,
        },
        config,
    )
}

#[derive(Clone, Copy)]
struct EdgeInputs<'a> {
    index: usize,
    dimensions: ImageDimensions,
    features: &'a [Feature],
    image: Option<(&'a GrayImage, &'a GrayImage)>,
}

#[allow(clippy::too_many_lines)]
fn measure_edge(
    first: EdgeInputs<'_>,
    second: EdgeInputs<'_>,
    config: EdgeMeasurementConfig,
) -> MosaicEdge {
    let matches = match_features(first.features, second.features, config.matching);
    let ransac = ransac_similarity(
        first.features,
        second.features,
        &matches,
        config.ransac_error,
    );
    let residuals = transform_residuals(
        first.features,
        second.features,
        &ransac.inliers,
        ransac.transform,
    );
    let residual_rms = if residuals.is_empty() {
        9_999.0
    } else {
        (residuals.iter().map(|value| value * value).sum::<f64>() / residuals.len() as f64).sqrt()
    };
    let average_hamming = if ransac.inliers.is_empty() {
        9_999.0
    } else {
        ransac
            .inliers
            .iter()
            .map(|candidate| {
                first.features[candidate.a]
                    .descriptor
                    .hamming_distance(&second.features[candidate.b].descriptor)
                    as f64
            })
            .sum::<f64>()
            / ransac.inliers.len() as f64
    };
    let average_spectral = if ransac.inliers.is_empty() {
        9_999.0
    } else {
        ransac
            .inliers
            .iter()
            .map(|candidate| {
                spectral_distance(
                    &first.features[candidate.a].spectral,
                    &second.features[candidate.b].spectral,
                )
            })
            .sum::<f64>()
            / ransac.inliers.len() as f64
    };
    let first_inliers: Vec<_> = ransac
        .inliers
        .iter()
        .map(|candidate| &first.features[candidate.a])
        .collect();
    let second_inliers: Vec<_> = ransac
        .inliers
        .iter()
        .map(|candidate| &second.features[candidate.b])
        .collect();
    let inlier_spread = feature_spread(&first_inliers).min(feature_spread(&second_inliers));
    let overlap_ratio = patch_overlap_ratio(
        first.dimensions.width,
        first.dimensions.height,
        ransac.transform,
        4,
    );
    let neighbor = neighbor_consistency(
        first.features,
        second.features,
        &ransac.inliers,
        ransac.transform,
        28.0,
        7.0,
        35.0_f64.to_radians(),
    );
    let geometry_score = edge_geometry_score(
        ransac.inliers.len(),
        average_hamming,
        residual_rms,
        config.ransac_error,
        overlap_ratio,
        neighbor.ratio,
    );
    let cheap_base = ransac.inliers.len() >= config.min_inliers
        && average_hamming <= config.max_hamming
        && residual_rms <= config.max_residual
        && inlier_spread >= config.min_spread
        && geometry_score >= config.min_geometry
        && neighbor.ratio >= config.min_neighbor;
    let cheap_expansion = ransac.inliers.len() >= config.expansion_min_inliers
        && average_hamming <= config.expansion_max_hamming
        && average_spectral <= config.expansion_max_spectral
        && residual_rms <= config.expansion_max_residual
        && inlier_spread >= config.expansion_min_spread
        && geometry_score >= config.expansion_min_geometry
        && neighbor.ratio >= config.expansion_min_neighbor;
    let overlap = if (cheap_base || cheap_expansion)
        && let (Some((first_image, first_foreground)), Some((second_image, second_foreground))) =
            (first.image, second.image)
    {
        image_overlap_ncc_masked(
            first_image,
            first_foreground,
            second_image,
            second_foreground,
            ransac.transform,
            config.ncc_step,
        )
    } else {
        OverlapCorrelation::default()
    };
    let evidence_kind = if first.image.is_some() && second.image.is_some() {
        EdgeEvidenceKind::ImageAssisted
    } else {
        EdgeEvidenceKind::DescriptorOnly
    };
    let descriptor_geometry_accepted = evidence_kind == EdgeEvidenceKind::ImageAssisted
        || (ransac.orientation_rms_degrees <= config.max_orientation_rms_degrees
            && ransac.pair_distance_rms <= config.max_pair_distance_rms);
    let relaxed_descriptor_geometry = ransac.orientation_rms_degrees
        <= config.corroboration_max_orientation_rms_degrees
        && ransac.pair_distance_rms <= config.corroboration_max_pair_distance_rms;
    let overlap_correlation = overlap.ncc.abs();
    let score = ransac.inliers.len() as f64 * 100.0 + geometry_score
        - average_hamming
        - residual_rms * 5.0
        - config.matching.spectral_weight * average_spectral
        + if evidence_kind == EdgeEvidenceKind::ImageAssisted {
            config.ncc_weight * overlap_correlation
        } else {
            0.0
        };
    let base_accepted = ransac.inliers.len() >= config.min_inliers
        && average_hamming <= config.max_hamming
        && residual_rms <= config.max_residual
        && inlier_spread >= config.min_spread
        && descriptor_geometry_accepted
        && (evidence_kind == EdgeEvidenceKind::DescriptorOnly
            || (overlap.pixels >= config.ncc_min_pixels
                && overlap_correlation >= config.min_correlation));
    let descriptor_corroboration_candidate = evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && ransac.inliers.len() >= config.min_inliers
        && average_hamming <= config.max_hamming
        && residual_rms <= config.max_residual
        && inlier_spread >= config.min_spread
        && geometry_score >= config.min_geometry
        && neighbor.ratio >= config.min_neighbor
        && relaxed_descriptor_geometry;
    let relaxed_accepted = evidence_kind == EdgeEvidenceKind::ImageAssisted
        && ransac.inliers.len() >= config.relaxed_min_inliers
        && average_hamming <= config.relaxed_max_hamming
        && residual_rms <= config.relaxed_max_residual
        && overlap_ratio >= config.relaxed_min_overlap_ratio
        && overlap.pixels >= config.relaxed_min_pixels
        && overlap_correlation >= config.relaxed_min_correlation
        && geometry_score >= config.relaxed_min_geometry
        && neighbor.ratio >= config.relaxed_min_neighbor;
    let accepted = base_accepted
        && geometry_score >= config.min_geometry
        && neighbor.ratio >= config.min_neighbor;

    MosaicEdge {
        a: first.index,
        b: second.index,
        transform_ab: ransac.transform,
        inliers: ransac.inliers.len(),
        distinct_hypotheses: ransac.distinct_hypotheses,
        second_best_inliers: ransac.second_best_inliers,
        inlier_margin: ransac.inlier_margin,
        hypothesis_score_margin: ransac.hypothesis_score_margin,
        orientation_rms_degrees: ransac.orientation_rms_degrees,
        pair_distance_rms: ransac.pair_distance_rms,
        average_hamming,
        average_spectral,
        residual_rms,
        inlier_spread,
        overlap_ratio,
        overlap_ncc: overlap.ncc,
        overlap_correlation,
        overlap_pixels: overlap.pixels,
        neighbor_consistency: neighbor.ratio,
        neighbor_hits: neighbor.hits,
        neighbor_total: neighbor.total,
        geometry_score,
        score,
        evidence_kind,
        descriptor_geometry_accepted,
        descriptor_corroboration_candidate,
        base_accepted,
        accepted,
        relaxed_accepted,
        topology_anchor_confirmed: false,
        provisional: false,
        cycle_confirmed: false,
        expanded: false,
        probabilistic_promoted: false,
        promotion_support: 0,
    }
}
