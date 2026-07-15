use super::*;

pub(in crate::frames) fn write_frame_patches_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let (components, ids) = frame_component_map(frames.len(), edges);
    let mut writer = csv::Writer::from_path(output_dir.join("patches.csv"))?;
    writer.write_record([
        "patch",
        "component_id",
        "component_size",
        "source_image",
        "features",
        "feature_cells_4x5",
        "foreground_coverage",
        "estimated",
        "x",
        "y",
        "rotation_deg",
    ])?;
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        let pose = poses[index];
        let component_id = ids[index];
        writer.write_record([
            name,
            component_id.to_string(),
            components[component_id.saturating_sub(1)].len().to_string(),
            frame.path.display().to_string(),
            frame.features.len().to_string(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5).to_string(),
            format!("{:.4}", frame.foreground_coverage),
            yes_no(pose.is_some()).to_owned(),
            if pose.is_some() {
                format!("{:.2}", pose.unwrap().tx)
            } else {
                String::new()
            },
            if pose.is_some() {
                format!("{:.2}", pose.unwrap().ty)
            } else {
                String::new()
            },
            if pose.is_some() {
                format!("{:.2}", pose.unwrap().angle.to_degrees())
            } else {
                String::new()
            },
        ])?;
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_anchor_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames, source);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let mut writer = csv::Writer::from_path(output_dir.join("topology-anchor-pairwise.csv"))?;
    writer.write_record([
        "topology_source",
        "a",
        "b",
        "edge_accepted",
        "topology_anchor_confirmed",
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
        "mean_anchor_descriptor_position_error",
        "mean_anchor_descriptor_direction_error_deg",
        "mean_anchor_descriptor_distance_deg",
    ])?;
    for edge in edges {
        let support = topology_anchor_transform_support(
            &anchors_by_frame[edge.a],
            &anchors_by_frame[edge.b],
            edge.transform_ab,
            6.0,
            45.0_f64.to_radians(),
            35.0_f64.to_radians(),
        );
        writer.write_record([
            topology_feature_source_name(source).to_owned(),
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted).to_owned(),
            yes_no(edge.topology_anchor_confirmed).to_owned(),
            support.matches.len().to_string(),
            format!("{:.4}", support.weighted_support),
            format!("{:.2}", support.mean_position_error),
            format!("{:.2}", support.mean_direction_error_degrees),
            format!("{:.2}", support.mean_descriptor_distance_degrees),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames, source);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let config = topology_promotion_config();
    let mut writer = csv::Writer::from_path(output_dir.join("topology-pairwise.csv"))?;
    writer.write_record([
        "topology_source",
        "a",
        "b",
        "edge_accepted",
        "topology_anchor_confirmed",
        "topology_support",
        "topology_weighted_support",
        "topology_combined_weighted_support",
        "ending_support",
        "bifurcation_support",
        "gap_support",
        "ordinary_endpoint_support",
        "border_endpoint_matches",
        "uncertain_endpoint_matches",
        "mean_position_error",
        "mean_endpoint_position_error",
        "mean_endpoint_direction_error_deg",
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
        "mean_anchor_descriptor_position_error",
        "mean_anchor_descriptor_direction_error_deg",
        "mean_anchor_descriptor_distance_deg",
        "soft_hard_bifurcation_support",
        "soft_hard_weighted_support",
        "mean_soft_hard_position_error",
        "mean_soft_hard_direction_error_deg",
        "legacy_topology_weighted_support",
        "legacy_bifurcation_support",
        "legacy_ordinary_endpoint_support",
        "ridgemap_topology_weighted_support",
        "ridgemap_bifurcation_support",
        "ridgemap_ordinary_endpoint_support",
    ])?;
    for edge in edges {
        let hard_support = topology_transform_support(
            topology_events_for_frame(&frames[edge.a], source),
            topology_events_for_frame(&frames[edge.b], source),
            edge.transform_ab,
            5.0,
        );
        let endpoint_support = endpoint_topology_transform_support(
            topology_endpoints_for_frame(&frames[edge.a], source),
            topology_endpoints_for_frame(&frames[edge.b], source),
            edge.transform_ab,
            5.0,
            35.0_f64.to_radians(),
        );
        let legacy_hard_support = topology_transform_support(
            &frames[edge.a].topology,
            &frames[edge.b].topology,
            edge.transform_ab,
            5.0,
        );
        let legacy_endpoint_support = endpoint_topology_transform_support(
            &frames[edge.a].topology_endpoints,
            &frames[edge.b].topology_endpoints,
            edge.transform_ab,
            5.0,
            35.0_f64.to_radians(),
        );
        let ridgemap_hard_support = topology_transform_support(
            &frames[edge.a].ridgemap_topology,
            &frames[edge.b].ridgemap_topology,
            edge.transform_ab,
            5.0,
        );
        let ridgemap_endpoint_support = endpoint_topology_transform_support(
            &frames[edge.a].ridgemap_endpoints,
            &frames[edge.b].ridgemap_endpoints,
            edge.transform_ab,
            5.0,
            35.0_f64.to_radians(),
        );
        let anchor_support = topology_anchor_transform_support(
            &anchors_by_frame[edge.a],
            &anchors_by_frame[edge.b],
            edge.transform_ab,
            6.0,
            45.0_f64.to_radians(),
            35.0_f64.to_radians(),
        );
        let soft_hard_support = soft_hard_bifurcation_transform_support(
            topology_soft_for_frame(&frames[edge.a], source),
            topology_events_for_frame(&frames[edge.a], source),
            topology_soft_for_frame(&frames[edge.b], source),
            topology_events_for_frame(&frames[edge.b], source),
            edge.transform_ab,
            5.0,
        );
        let topology_weighted = topology_weighted_support(
            hard_support.ending,
            hard_support.bifurcation,
            hard_support.gap,
            endpoint_support.ordinary_support,
        );
        let legacy_topology_weighted = topology_weighted_support(
            legacy_hard_support.ending,
            legacy_hard_support.bifurcation,
            legacy_hard_support.gap,
            legacy_endpoint_support.ordinary_support,
        );
        let ridgemap_topology_weighted = topology_weighted_support(
            ridgemap_hard_support.ending,
            ridgemap_hard_support.bifurcation,
            ridgemap_hard_support.gap,
            ridgemap_endpoint_support.ordinary_support,
        );
        let combined_weighted = topology_combined_weighted_support(
            topology_weighted,
            anchor_support.weighted_support,
            soft_hard_support.weighted_support,
            config,
        );
        writer.write_record([
            topology_feature_source_name(source).to_owned(),
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted).to_owned(),
            yes_no(edge.topology_anchor_confirmed).to_owned(),
            (hard_support.ending
                + hard_support.bifurcation
                + hard_support.gap
                + endpoint_support.ordinary_support)
                .to_string(),
            topology_weighted.to_string(),
            format!("{:.4}", combined_weighted),
            hard_support.ending.to_string(),
            hard_support.bifurcation.to_string(),
            hard_support.gap.to_string(),
            endpoint_support.ordinary_support.to_string(),
            endpoint_support.border_matches.to_string(),
            endpoint_support.uncertain_matches.to_string(),
            format!("{:.2}", hard_support.mean_position_error),
            format!("{:.2}", endpoint_support.mean_position_error),
            format!("{:.2}", endpoint_support.mean_direction_error_degrees),
            anchor_support.matches.len().to_string(),
            format!("{:.4}", anchor_support.weighted_support),
            format!("{:.2}", anchor_support.mean_position_error),
            format!("{:.2}", anchor_support.mean_direction_error_degrees),
            format!("{:.2}", anchor_support.mean_descriptor_distance_degrees),
            soft_hard_support.bifurcation_support.to_string(),
            format!("{:.4}", soft_hard_support.weighted_support),
            format!("{:.2}", soft_hard_support.mean_position_error),
            format!("{:.2}", soft_hard_support.mean_direction_error_degrees),
            legacy_topology_weighted.to_string(),
            legacy_hard_support.bifurcation.to_string(),
            legacy_endpoint_support.ordinary_support.to_string(),
            ridgemap_topology_weighted.to_string(),
            ridgemap_hard_support.bifurcation.to_string(),
            ridgemap_endpoint_support.ordinary_support.to_string(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let topology_evidence = frame_topology_evidence(frames, source);
    let anchor_descriptors = frame_topology_anchor_descriptors(frames, source);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let topology_config = topology_promotion_config();
    let (_, ids) = frame_component_map(frames.len(), edges);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut writer = csv::Writer::from_path(output_dir.join("pairwise-matches.csv"))?;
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
        "topology_anchor_confirmed",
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
        "angle_deg",
        "tx",
        "ty",
    ])?;
    for edge in ordered {
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        let contact_support =
            contact_blob_support_summary(frames, edge.a, edge.b, edge.transform_ab);
        let topology_stats = topology_hypothesis_stats(
            &topology_evidence,
            &anchors_by_frame,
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
        writer.write_record([
            frame_name(edge.a),
            frame_name(edge.b),
            format!("{:?}", edge.evidence_kind),
            yes_no(edge.descriptor_geometry_accepted).to_owned(),
            yes_no(edge.descriptor_corroboration_candidate).to_owned(),
            component.to_string(),
            yes_no(edge.accepted).to_owned(),
            yes_no(edge.base_accepted).to_owned(),
            yes_no(edge.relaxed_accepted).to_owned(),
            yes_no(edge.topology_anchor_confirmed).to_owned(),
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
            format!("{:.2}", edge.transform_ab.angle.to_degrees()),
            format!("{:.2}", edge.transform_ab.tx),
            format!("{:.2}", edge.transform_ab.ty),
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
