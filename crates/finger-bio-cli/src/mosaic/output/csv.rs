use super::*;
use crate::topology_common::{
    topology_anchor_descriptors_for, topology_anchors_by_item, topology_promotion_config,
};
use finger_bio_core::{
    EdgeEvidenceContext, EdgeEvidenceVector, HAND_TUNED_EDGE_PROBABILITY_MODEL,
    topology_hypothesis_stats,
};

pub(in crate::mosaic) fn write_patches_csv(
    output: &Path,
    result: &SimulationResult,
) -> AppResult<()> {
    let (components, ids) = component_map(result.patches.len(), &result.edges);
    let mut writer = ::csv::Writer::from_path(output.join("patches.csv"))?;
    writer.write_record([
        "patch",
        "component_id",
        "component_size",
        "identity",
        "source_image",
        "center_x",
        "center_y",
        "rotation_deg",
        "foreground_coverage",
        "features",
        "estimated",
        "angle_error_deg",
        "translation_error",
    ])?;
    for patch in &result.patches {
        let index = patch.raw.index;
        let pose = result.poses[index];
        let component_id = ids[index];
        writer.write_record([
            patch.raw.name.clone(),
            component_id.to_string(),
            components[component_id - 1].len().to_string(),
            patch.raw.identity.clone(),
            patch.raw.source_path.display().to_string(),
            format!("{:.2}", patch.raw.center_x),
            format!("{:.2}", patch.raw.center_y),
            format!("{:.2}", patch.raw.rotation_degrees),
            format!("{:.4}", patch.foreground_coverage),
            patch.features.len().to_string(),
            yes_no(pose.is_some()).to_owned(),
            pose.map(|value| {
                format!(
                    "{:.2}",
                    transform_angle_error_degrees(value, result.ground_truth[index])
                )
            })
            .unwrap_or_default(),
            pose.map(|value| {
                format!(
                    "{:.2}",
                    transform_translation_error(value, result.ground_truth[index])
                )
            })
            .unwrap_or_default(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn finite_or_blank(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.2}")
    } else {
        String::new()
    }
}

pub(in crate::mosaic) fn write_edges_csv(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> AppResult<()> {
    let topology_evidence = mosaic_topology_evidence(&result.patches, options);
    let topology_config = topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors_for(&topology_evidence);
    let anchors_by_patch = topology_anchors_by_item(result.patches.len(), &anchor_descriptors);
    let (_, ids) = component_map(result.patches.len(), &result.edges);
    let mut edges: Vec<_> = result.edges.iter().enumerate().collect();
    edges.sort_by(|left, right| {
        right
            .1
            .accepted
            .cmp(&left.1.accepted)
            .then_with(|| right.1.score.total_cmp(&left.1.score))
    });
    let mut writer = ::csv::Writer::from_path(output.join("pairwise-matches.csv"))?;
    writer.write_record([
        "a",
        "b",
        "evidence_kind",
        "descriptor_geometry_accepted",
        "descriptor_corroboration_candidate",
        "component_id",
        "accepted",
        "base_accepted",
        "relaxed_accepted",
        "provisional",
        "probabilistic_promoted",
        "cycle_confirmed",
        "expanded",
        "promotion_support",
        "inliers",
        "distinct_hypotheses",
        "second_best_inliers",
        "inlier_margin",
        "hypothesis_score_margin",
        "orientation_rms_deg",
        "pair_distance_rms",
        "avg_hamming",
        "avg_spectral",
        "residual_rms",
        "inlier_spread",
        "estimated_overlap_ratio",
        "overlap_ncc",
        "overlap_corr",
        "overlap_pixels",
        "neighbor_consistency",
        "neighbor_hits",
        "neighbor_total",
        "geometry_score",
        "score",
        "contact_blob_matches",
        "contact_blob_weighted_support",
        "contact_blob_mean_anchor_error",
        "contact_blob_mean_relative_error",
        "contact_blob_mean_orientation_error_deg",
        "contact_blob_promotable",
        "contact_blob_promotion_applied",
        "contact_blob_refine_attempted",
        "contact_blob_refine_rejection_reason",
        "contact_blob_angle_refined",
        "contact_blob_refine_ridge_samples",
        "contact_blob_refine_ridge_weight",
        "contact_blob_refine_raw_correction_deg",
        "contact_blob_refine_applied_correction_deg",
        "contact_blob_refine_rms_before_deg",
        "contact_blob_refine_rms_after_deg",
        "contact_blob_refine_support_matches_before",
        "contact_blob_refine_support_matches_after",
        "contact_blob_refine_weighted_support_before",
        "contact_blob_refine_weighted_support_after",
        "contact_blob_refined_support_matches",
        "contact_blob_refined_weighted_support",
        "contact_blob_refined_anchor_error",
        "contact_blob_refined_relative_error",
        "contact_blob_refined_orientation_error_deg",
        "evidence_model",
        "evidence_inlier_quality",
        "evidence_hamming_quality",
        "evidence_residual_quality",
        "evidence_geometry_quality",
        "evidence_neighbor_quality",
        "evidence_transform_quality",
        "evidence_descriptor_geometry_disagreement",
        "evidence_topology_support",
        "evidence_topology_anchor_support",
        "evidence_contact_blob_support",
        "evidence_cycle_support",
        "evidence_ambiguity_penalty",
        "evidence_log_odds",
        "evidence_heuristic_probability",
        "evidence_bias_log_odds",
        "evidence_descriptor_log_odds",
        "evidence_descriptor_geometry_log_odds",
        "evidence_topology_log_odds",
        "evidence_anchor_log_odds",
        "evidence_contact_blob_log_odds",
        "evidence_cycle_log_odds",
        "evidence_ambiguity_log_odds",
        "ridge_angle_samples",
        "ridge_angle_weight",
        "ridge_angle_raw_correction_deg",
        "ridge_angle_applied_correction_deg",
        "ridge_angle_rms_before_deg",
        "ridge_angle_rms_after_deg",
        "ridge_refined_angle_deg",
        "ridge_refined_gt_angle_error_deg",
        "ridge_refined_gt_translation_error",
        "angle_deg",
        "tx",
        "ty",
        "truth_overlap_ratio",
        "gt_angle_error_deg",
        "gt_translation_error",
    ])?;
    for (edge_index, edge) in edges {
        let truth = result.ground_truth[edge.b]
            .inverse()
            .compose(result.ground_truth[edge.a]);
        let promotion_audit = &result.contact_blob_promotion_audit[edge_index];
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        let truth_overlap = patch_overlap_ratio(
            result.patches[edge.a].raw.image.width(),
            result.patches[edge.a].raw.image.height(),
            truth,
            2,
        );
        let contact_support =
            contact_blob_support_summary(&result.patches, edge.a, edge.b, edge.transform_ab);
        let topology_stats = topology_hypothesis_stats(
            &topology_evidence,
            &anchors_by_patch,
            edge.a,
            edge.b,
            edge.transform_ab,
            topology_config,
        );
        let evidence = EdgeEvidenceVector::from_edge(
            edge,
            EdgeEvidenceContext {
                topology_support: topology_stats.topology_weighted_support as f64
                    + topology_stats.soft_hard_weighted_support,
                topology_anchor_support: topology_stats.anchor_descriptor_weighted_support,
                contact_blob_support: contact_support.weighted_support,
                cycle_confirmed: edge.cycle_confirmed,
            },
        );
        let evidence_score = evidence.score();
        let ridge_refinement =
            ridge_angle_refinement(&result.patches, edge.a, edge.b, edge.transform_ab);
        writer.write_record([
            result.patches[edge.a].raw.name.clone(),
            result.patches[edge.b].raw.name.clone(),
            format!("{:?}", edge.evidence_kind),
            yes_no(edge.descriptor_geometry_accepted).to_owned(),
            yes_no(edge.descriptor_corroboration_candidate).to_owned(),
            component.to_string(),
            yes_no(edge.accepted).to_owned(),
            yes_no(edge.base_accepted).to_owned(),
            yes_no(edge.relaxed_accepted).to_owned(),
            yes_no(edge.provisional).to_owned(),
            yes_no(edge.probabilistic_promoted).to_owned(),
            yes_no(edge.cycle_confirmed).to_owned(),
            yes_no(edge.expanded).to_owned(),
            edge.promotion_support.to_string(),
            edge.inliers.to_string(),
            edge.distinct_hypotheses.to_string(),
            edge.second_best_inliers.to_string(),
            edge.inlier_margin.to_string(),
            format!("{:.2}", edge.hypothesis_score_margin),
            format!("{:.2}", edge.orientation_rms_degrees),
            format!("{:.2}", edge.pair_distance_rms),
            format!("{:.2}", edge.average_hamming),
            format!("{:.4}", edge.average_spectral),
            format!("{:.2}", edge.residual_rms),
            format!("{:.2}", edge.inlier_spread),
            format!("{:.3}", edge.overlap_ratio),
            format!("{:.4}", edge.overlap_ncc),
            format!("{:.4}", edge.overlap_correlation),
            edge.overlap_pixels.to_string(),
            format!("{:.3}", edge.neighbor_consistency),
            edge.neighbor_hits.to_string(),
            edge.neighbor_total.to_string(),
            format!("{:.2}", edge.geometry_score),
            format!("{:.2}", edge.score),
            contact_support.matches.to_string(),
            format!("{:.4}", contact_support.weighted_support),
            finite_or_blank(contact_support.mean_anchor_error),
            finite_or_blank(contact_support.mean_relative_error),
            finite_or_blank(contact_support.mean_orientation_error_degrees),
            yes_no(contact_blob_support_promotable(&contact_support)).to_owned(),
            yes_no(promotion_audit.promoted).to_owned(),
            yes_no(promotion_audit.refinement_attempted).to_owned(),
            if promotion_audit.refinement_attempted {
                promotion_audit.refinement_rejection_reason.clone()
            } else {
                "not_promoted".to_owned()
            },
            yes_no(promotion_audit.angle_refined).to_owned(),
            promotion_audit.ridge_samples.to_string(),
            format!("{:.4}", promotion_audit.ridge_weight),
            finite_or_blank(promotion_audit.raw_correction_degrees),
            finite_or_blank(promotion_audit.applied_correction_degrees),
            finite_or_blank(promotion_audit.rms_before_degrees),
            finite_or_blank(promotion_audit.rms_after_degrees),
            promotion_audit.support_matches_before.to_string(),
            promotion_audit.support_matches_after.to_string(),
            format!("{:.4}", promotion_audit.weighted_support_before),
            format!("{:.4}", promotion_audit.weighted_support_after),
            promotion_audit.refined_support_matches.to_string(),
            format!("{:.4}", promotion_audit.refined_weighted_support),
            finite_or_blank(promotion_audit.refined_mean_anchor_error),
            finite_or_blank(promotion_audit.refined_mean_relative_error),
            finite_or_blank(promotion_audit.refined_mean_orientation_error_degrees),
            HAND_TUNED_EDGE_PROBABILITY_MODEL.name.to_owned(),
            format!("{:.4}", evidence.inlier_quality),
            format!("{:.4}", evidence.hamming_quality),
            format!("{:.4}", evidence.residual_quality),
            format!("{:.4}", evidence.geometry_quality),
            format!("{:.4}", evidence.neighbor_quality),
            format!("{:.4}", evidence.transform_quality),
            format!("{:.4}", evidence.descriptor_geometry_disagreement),
            format!("{:.4}", evidence.topology_support),
            format!("{:.4}", evidence.topology_anchor_support),
            format!("{:.4}", evidence.contact_blob_support),
            format!("{:.4}", evidence.cycle_support),
            format!("{:.4}", evidence.ambiguity_penalty),
            format!("{:.4}", evidence_score.log_odds),
            format!("{:.6}", evidence_score.heuristic_probability),
            format!("{:.4}", evidence_score.bias),
            format!(
                "{:.4}",
                evidence_score.inliers
                    + evidence_score.hamming
                    + evidence_score.residual
                    + evidence_score.geometry
                    + evidence_score.neighbor
                    + evidence_score.transform
            ),
            format!("{:.4}", evidence_score.descriptor_geometry),
            format!("{:.4}", evidence_score.topology),
            format!("{:.4}", evidence_score.topology_anchor),
            format!("{:.4}", evidence_score.contact_blob),
            format!("{:.4}", evidence_score.cycle),
            format!("{:.4}", evidence_score.ambiguity),
            ridge_refinement.samples.to_string(),
            format!("{:.4}", ridge_refinement.weight),
            format!("{:.2}", ridge_refinement.raw_correction.to_degrees()),
            format!("{:.2}", ridge_refinement.applied_correction.to_degrees()),
            finite_or_blank(ridge_refinement.rms_before.to_degrees()),
            finite_or_blank(ridge_refinement.rms_after.to_degrees()),
            format!(
                "{:.2}",
                ridge_refinement.refined_transform.angle.to_degrees()
            ),
            format!(
                "{:.2}",
                transform_angle_error_degrees(ridge_refinement.refined_transform, truth)
            ),
            format!(
                "{:.2}",
                transform_translation_error(ridge_refinement.refined_transform, truth)
            ),
            format!("{:.2}", edge.transform_ab.angle.to_degrees()),
            format!("{:.2}", edge.transform_ab.tx),
            format!("{:.2}", edge.transform_ab.ty),
            format!("{:.3}", truth_overlap),
            format!(
                "{:.2}",
                transform_angle_error_degrees(edge.transform_ab, truth)
            ),
            format!(
                "{:.2}",
                transform_translation_error(edge.transform_ab, truth)
            ),
        ])?;
    }
    writer.flush()?;
    Ok(())
}
