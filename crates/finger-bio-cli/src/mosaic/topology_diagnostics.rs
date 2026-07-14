use std::path::Path;

use finger_bio_core::{
    TopologyPatchEvidence, patch_overlap_ratio, topology_hypothesis_stats,
    transform_angle_error_degrees, transform_translation_error,
};

use super::metrics::AUDIT_FUZZY_TRUTH_OVERLAP;
use super::{AppResult, MosaicOptions, MosaicPatch, SimulationResult, TopologyPromotionDiagnostic};
use crate::common::yes_no;
use crate::topology_common::{
    topology_anchor_descriptors_for, topology_anchors_by_item, topology_promotion_config,
};

pub(super) fn mosaic_topology_evidence<'a>(
    patches: &'a [MosaicPatch],
    options: &MosaicOptions,
) -> Vec<TopologyPatchEvidence<'a>> {
    patches
        .iter()
        .enumerate()
        .map(|(index, patch)| TopologyPatchEvidence {
            index,
            dimensions: patch.raw.image.dimensions(),
            features: &patch.features,
            topology_binary: &patch.topology_binary,
            topology_events: if options.use_legacy_topology {
                &patch.topology
            } else {
                &patch.ridgemap_topology
            },
            topology_soft: if options.use_legacy_topology {
                &patch.topology_soft
            } else {
                &patch.ridgemap_topology_soft
            },
            topology_endpoints: if options.use_legacy_topology {
                &patch.topology_endpoints
            } else {
                &patch.ridgemap_topology_endpoints
            },
            topology_orientation: &patch.topology_orientation,
            topology_coherence: &patch.topology_coherence,
        })
        .collect()
}

pub(super) fn write_topology_promotion_diagnostics_csv(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> AppResult<()> {
    let rows = topology_promotion_diagnostics(result, options, "", "", "", 0);
    let mut writer = csv::Writer::from_path(output.join("topology-promotions.csv"))?;
    writer.write_record([
        "a",
        "b",
        "correct",
        "truth_overlap_ratio",
        "gt_angle_error_deg",
        "gt_translation_error",
        "inliers",
        "avg_hamming",
        "avg_spectral",
        "residual_rms",
        "inlier_spread",
        "orientation_rms_deg",
        "pair_distance_rms",
        "estimated_overlap_ratio",
        "neighbor_consistency",
        "neighbor_hits",
        "neighbor_total",
        "geometry_score",
        "score",
        "angle_deg",
        "tx",
        "ty",
        "topology_support",
        "topology_weighted_support",
        "topology_combined_weighted_support",
        "ending_support",
        "bifurcation_support",
        "gap_support",
        "ordinary_endpoint_support",
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
    ])?;
    for row in rows {
        writer.write_record([
            row.a,
            row.b,
            yes_no(row.correct).to_owned(),
            format!("{:.4}", row.truth_overlap_ratio),
            format!("{:.2}", row.gt_angle_error_degrees),
            format!("{:.2}", row.gt_translation_error),
            row.inliers.to_string(),
            format!("{:.2}", row.average_hamming),
            format!("{:.4}", row.average_spectral),
            format!("{:.2}", row.residual_rms),
            format!("{:.2}", row.inlier_spread),
            format!("{:.2}", row.orientation_rms_degrees),
            format!("{:.2}", row.pair_distance_rms),
            format!("{:.4}", row.estimated_overlap_ratio),
            format!("{:.4}", row.neighbor_consistency),
            row.neighbor_hits.to_string(),
            row.neighbor_total.to_string(),
            format!("{:.2}", row.geometry_score),
            format!("{:.2}", row.score),
            format!("{:.2}", row.angle_degrees),
            format!("{:.2}", row.tx),
            format!("{:.2}", row.ty),
            row.topology_support.to_string(),
            row.topology_weighted_support.to_string(),
            format!("{:.4}", row.topology_combined_weighted_support),
            row.ending_support.to_string(),
            row.bifurcation_support.to_string(),
            row.gap_support.to_string(),
            row.ordinary_endpoint_support.to_string(),
            row.anchor_descriptor_matches.to_string(),
            format!("{:.4}", row.anchor_descriptor_weighted_support),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn topology_promotion_diagnostics(
    result: &SimulationResult,
    options: &MosaicOptions,
    case_name: &str,
    run_id: &str,
    identity: &str,
    seed: u64,
) -> Vec<TopologyPromotionDiagnostic> {
    let evidence = mosaic_topology_evidence(&result.patches, options);
    let config = topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors_for(&evidence);
    let anchors_by_patch = topology_anchors_by_item(result.patches.len(), &anchor_descriptors);
    let mut edges: Vec<_> = result
        .edges
        .iter()
        .filter(|edge| edge.accepted && edge.topology_anchor_confirmed)
        .collect();
    edges.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.a.cmp(&right.a))
            .then_with(|| left.b.cmp(&right.b))
    });
    edges
        .into_iter()
        .map(|edge| {
            let truth = result.ground_truth[edge.b]
                .inverse()
                .compose(result.ground_truth[edge.a]);
            let truth_overlap = patch_overlap_ratio(
                result.patches[edge.a].raw.image.width(),
                result.patches[edge.a].raw.image.height(),
                truth,
                2,
            );
            let angle_error = transform_angle_error_degrees(edge.transform_ab, truth);
            let translation_error = transform_translation_error(edge.transform_ab, truth);
            let correct = truth_overlap >= AUDIT_FUZZY_TRUTH_OVERLAP
                && angle_error <= options.audit_max_angle
                && translation_error <= options.audit_max_translation;
            let stats = topology_hypothesis_stats(
                &evidence,
                &anchors_by_patch,
                edge.a,
                edge.b,
                edge.transform_ab,
                config,
            );
            TopologyPromotionDiagnostic {
                case_name: case_name.to_owned(),
                run_id: run_id.to_owned(),
                identity: identity.to_owned(),
                seed,
                a: result.patches[edge.a].raw.name.clone(),
                b: result.patches[edge.b].raw.name.clone(),
                correct,
                truth_overlap_ratio: truth_overlap,
                gt_angle_error_degrees: angle_error,
                gt_translation_error: translation_error,
                inliers: edge.inliers,
                average_hamming: edge.average_hamming,
                average_spectral: edge.average_spectral,
                residual_rms: edge.residual_rms,
                inlier_spread: edge.inlier_spread,
                orientation_rms_degrees: edge.orientation_rms_degrees,
                pair_distance_rms: edge.pair_distance_rms,
                estimated_overlap_ratio: edge.overlap_ratio,
                neighbor_consistency: edge.neighbor_consistency,
                neighbor_hits: edge.neighbor_hits,
                neighbor_total: edge.neighbor_total,
                geometry_score: edge.geometry_score,
                score: edge.score,
                angle_degrees: edge.transform_ab.angle.to_degrees(),
                tx: edge.transform_ab.tx,
                ty: edge.transform_ab.ty,
                topology_support: stats.topology_support,
                topology_weighted_support: stats.topology_weighted_support,
                topology_combined_weighted_support: stats.topology_combined_weighted_support,
                ending_support: stats.ending_support,
                bifurcation_support: stats.bifurcation_support,
                gap_support: stats.gap_support,
                ordinary_endpoint_support: stats.ordinary_endpoint_support,
                anchor_descriptor_matches: stats.anchor_descriptor_matches,
                anchor_descriptor_weighted_support: stats.anchor_descriptor_weighted_support,
            }
        })
        .collect()
}
