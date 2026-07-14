use super::*;

pub(super) fn write_frame_hypothesis_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    matching: MatchConfig,
    measurement: EdgeMeasurementConfig,
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let config = topology_promotion_config();
    let anchor_descriptors = frame_topology_anchor_descriptors(frames, source);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut hypotheses_writer = csv::Writer::from_path(output_dir.join("hypothesis-pairwise.csv"))?;
    hypotheses_writer.write_record([
        "topology_source",
        "a",
        "b",
        "edge_accepted",
        "topology_anchor_confirmed",
        "hypothesis_rank",
        "inliers",
        "avg_hamming",
        "residual_rms",
        "orientation_rms_deg",
        "pair_distance_rms",
        "quality",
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
        "border_endpoint_matches",
        "uncertain_endpoint_matches",
        "mean_topology_error",
        "mean_endpoint_position_error",
        "mean_endpoint_direction_error_deg",
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
        "mean_anchor_descriptor_position_error",
        "mean_anchor_descriptor_direction_error_deg",
        "mean_anchor_descriptor_distance_deg",
        "soft_anchor_support",
        "soft_geometry_support",
        "soft_continuation_support",
        "soft_junction_support",
        "soft_weighted_support",
        "mean_soft_position_error",
        "mean_soft_direction_error_deg",
        "soft_hard_bifurcation_support",
        "soft_hard_geometry_support",
        "soft_hard_weighted_support",
        "mean_soft_hard_position_error",
        "mean_soft_hard_direction_error_deg",
        "contact_blob_matches",
        "contact_blob_weighted_support",
        "contact_blob_mean_anchor_error",
        "contact_blob_mean_relative_error",
        "contact_blob_mean_orientation_error_deg",
        "contact_blob_promotable",
    ])?;
    let mut inliers_writer = csv::Writer::from_path(output_dir.join("hypothesis-inliers.csv"))?;
    inliers_writer.write_record([
        "a",
        "b",
        "hypothesis_rank",
        "match_index",
        "feature_a",
        "feature_b",
        "descriptor_distance",
        "ax",
        "ay",
        "bx",
        "by",
        "predicted_bx",
        "predicted_by",
        "residual",
    ])?;
    let mut soft_matches_writer =
        csv::Writer::from_path(output_dir.join("hypothesis-soft-matches.csv"))?;
    soft_matches_writer.write_record([
        "a",
        "b",
        "hypothesis_rank",
        "match_index",
        "kind",
        "event_a",
        "event_b",
        "geometry_consistent",
        "position_error",
        "direction_error_deg",
        "length_error",
        "score",
    ])?;
    let mut soft_hard_matches_writer =
        csv::Writer::from_path(output_dir.join("hypothesis-soft-hard-matches.csv"))?;
    soft_hard_matches_writer.write_record([
        "a",
        "b",
        "hypothesis_rank",
        "match_index",
        "soft_frame",
        "soft_event",
        "hard_frame",
        "hard_event",
        "geometry_consistent",
        "position_error",
        "direction_error_deg",
        "score",
    ])?;
    let mut endpoint_matches_writer =
        csv::Writer::from_path(output_dir.join("hypothesis-endpoint-matches.csv"))?;
    endpoint_matches_writer.write_record([
        "a",
        "b",
        "hypothesis_rank",
        "match_index",
        "class",
        "endpoint_a",
        "endpoint_b",
        "hard_support",
        "position_error",
        "direction_error_deg",
        "score",
    ])?;
    let mut anchor_matches_writer =
        csv::Writer::from_path(output_dir.join("hypothesis-anchor-descriptor-matches.csv"))?;
    anchor_matches_writer.write_record([
        "a",
        "b",
        "hypothesis_rank",
        "match_index",
        "kind",
        "anchor_a",
        "anchor_b",
        "position_error",
        "direction_error_deg",
        "descriptor_distance_deg",
        "shared_cells",
        "score",
    ])?;
    for edge in ordered {
        let tentative =
            match_features(&frames[edge.a].features, &frames[edge.b].features, matching);
        let ransac = ransac_similarity(
            &frames[edge.a].features,
            &frames[edge.b].features,
            &tentative,
            measurement.ransac_error,
        );
        for (rank, hypothesis) in ransac.hypotheses.iter().enumerate() {
            let hard_support = topology_transform_support(
                topology_events_for_frame(&frames[edge.a], source),
                topology_events_for_frame(&frames[edge.b], source),
                hypothesis.transform,
                5.0,
            );
            let soft_support = soft_topology_transform_support(
                topology_soft_for_frame(&frames[edge.a], source),
                topology_soft_for_frame(&frames[edge.b], source),
                hypothesis.transform,
                6.0,
            );
            let soft_hard_support = soft_hard_bifurcation_transform_support(
                topology_soft_for_frame(&frames[edge.a], source),
                topology_events_for_frame(&frames[edge.a], source),
                topology_soft_for_frame(&frames[edge.b], source),
                topology_events_for_frame(&frames[edge.b], source),
                hypothesis.transform,
                5.0,
            );
            let endpoint_support = endpoint_topology_transform_support(
                topology_endpoints_for_frame(&frames[edge.a], source),
                topology_endpoints_for_frame(&frames[edge.b], source),
                hypothesis.transform,
                5.0,
                35.0_f64.to_radians(),
            );
            let anchor_support = topology_anchor_transform_support(
                &anchors_by_frame[edge.a],
                &anchors_by_frame[edge.b],
                hypothesis.transform,
                6.0,
                45.0_f64.to_radians(),
                35.0_f64.to_radians(),
            );
            let topology_weighted = topology_weighted_support(
                hard_support.ending,
                hard_support.bifurcation,
                hard_support.gap,
                endpoint_support.ordinary_support,
            );
            let combined_weighted = topology_combined_weighted_support(
                topology_weighted,
                anchor_support.weighted_support,
                soft_hard_support.weighted_support,
                config,
            );
            let contact_support =
                contact_blob_support_summary(frames, edge.a, edge.b, hypothesis.transform);
            hypotheses_writer.write_record([
                topology_feature_source_name(source).to_owned(),
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted).to_owned(),
                yes_no(edge.topology_anchor_confirmed).to_owned(),
                (rank + 1).to_string(),
                hypothesis.inliers.len().to_string(),
                format!(
                    "{:.2}",
                    average_hamming_distance(
                        &frames[edge.a].features,
                        &frames[edge.b].features,
                        &hypothesis.inliers,
                    )
                ),
                format!("{:.2}", hypothesis.residual_rms),
                format!("{:.2}", hypothesis.orientation_rms_degrees),
                format!("{:.2}", hypothesis.pair_distance_rms),
                format!("{:.2}", hypothesis.quality),
                format!("{:.2}", hypothesis.transform.angle.to_degrees()),
                format!("{:.2}", hypothesis.transform.tx),
                format!("{:.2}", hypothesis.transform.ty),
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
                soft_support.anchor_support.to_string(),
                soft_support.geometry_support.to_string(),
                soft_support.continuation_support.to_string(),
                soft_support.junction_support.to_string(),
                format!("{:.4}", soft_support.weighted_support),
                format!("{:.2}", soft_support.mean_position_error),
                format!("{:.2}", soft_support.mean_direction_error_degrees),
                soft_hard_support.bifurcation_support.to_string(),
                soft_hard_support.geometry_support.to_string(),
                format!("{:.4}", soft_hard_support.weighted_support),
                format!("{:.2}", soft_hard_support.mean_position_error),
                format!("{:.2}", soft_hard_support.mean_direction_error_degrees),
                contact_support.matches.to_string(),
                format!("{:.4}", contact_support.weighted_support),
                finite_or_blank(contact_support.mean_anchor_error),
                finite_or_blank(contact_support.mean_relative_error),
                finite_or_blank(contact_support.mean_orientation_error_degrees),
                yes_no(contact_blob_support_promotable(&contact_support)).to_owned(),
            ])?;
            for (match_index, soft_match) in soft_support.matches.iter().enumerate() {
                soft_matches_writer.write_record([
                    frame_name(edge.a),
                    frame_name(edge.b),
                    (rank + 1).to_string(),
                    match_index.to_string(),
                    soft_topology_kind_name(
                        topology_soft_for_frame(&frames[edge.a], source)[soft_match.first].kind,
                    )
                    .to_owned(),
                    soft_match.first.to_string(),
                    soft_match.second.to_string(),
                    yes_no(soft_match.geometry_consistent).to_owned(),
                    format!("{:.2}", soft_match.position_error),
                    format!("{:.2}", soft_match.direction_error_degrees),
                    format!("{:.2}", soft_match.length_error),
                    format!("{:.5}", soft_match.score),
                ])?;
            }
            for (match_index, soft_hard_match) in soft_hard_support.matches.iter().enumerate() {
                let (soft_frame, soft_event, hard_frame, hard_event) = if soft_hard_match.soft_first
                {
                    (
                        frame_name(edge.a),
                        soft_hard_match.soft_index,
                        frame_name(edge.b),
                        soft_hard_match.hard_index,
                    )
                } else {
                    (
                        frame_name(edge.b),
                        soft_hard_match.soft_index,
                        frame_name(edge.a),
                        soft_hard_match.hard_index,
                    )
                };
                soft_hard_matches_writer.write_record([
                    frame_name(edge.a),
                    frame_name(edge.b),
                    (rank + 1).to_string(),
                    match_index.to_string(),
                    soft_frame,
                    soft_event.to_string(),
                    hard_frame,
                    hard_event.to_string(),
                    yes_no(soft_hard_match.geometry_consistent).to_owned(),
                    format!("{:.2}", soft_hard_match.position_error),
                    format!("{:.2}", soft_hard_match.direction_error_degrees),
                    format!("{:.5}", soft_hard_match.score),
                ])?;
            }
            for (match_index, endpoint_match) in endpoint_support.matches.iter().enumerate() {
                endpoint_matches_writer.write_record([
                    frame_name(edge.a),
                    frame_name(edge.b),
                    (rank + 1).to_string(),
                    match_index.to_string(),
                    endpoint_class_name(endpoint_match.class).to_owned(),
                    endpoint_match.first.to_string(),
                    endpoint_match.second.to_string(),
                    yes_no(endpoint_match.hard_support).to_owned(),
                    format!("{:.2}", endpoint_match.position_error),
                    format!("{:.2}", endpoint_match.direction_error_degrees),
                    format!("{:.5}", endpoint_match.score),
                ])?;
            }
            for (match_index, anchor_match) in anchor_support.matches.iter().enumerate() {
                let anchor_a = &anchors_by_frame[edge.a][anchor_match.first];
                let anchor_b = &anchors_by_frame[edge.b][anchor_match.second];
                anchor_matches_writer.write_record([
                    frame_name(edge.a),
                    frame_name(edge.b),
                    (rank + 1).to_string(),
                    match_index.to_string(),
                    topology_anchor_kind_name(anchor_a.kind).to_owned(),
                    anchor_a.anchor_index.to_string(),
                    anchor_b.anchor_index.to_string(),
                    format!("{:.2}", anchor_match.position_error),
                    format!("{:.2}", anchor_match.direction_error_degrees),
                    format!("{:.2}", anchor_match.descriptor_distance_degrees),
                    anchor_match.shared_cells.to_string(),
                    format!("{:.5}", anchor_match.score),
                ])?;
            }
            append_hypothesis_inliers(
                &mut inliers_writer,
                edge.a,
                edge.b,
                rank + 1,
                &frames[edge.a].features,
                &frames[edge.b].features,
                hypothesis,
            )?;
        }
    }
    hypotheses_writer.flush()?;
    inliers_writer.flush()?;
    soft_matches_writer.flush()?;
    soft_hard_matches_writer.flush()?;
    endpoint_matches_writer.flush()?;
    anchor_matches_writer.flush()?;
    Ok(())
}

pub(super) fn write_frame_topology_hypothesis_summary_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    matching: MatchConfig,
    measurement: EdgeMeasurementConfig,
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let evidence = frame_topology_evidence(frames, source);
    let config = topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors_for(&evidence);
    let anchors_by_frame = topology_anchors_by_item(frames.len(), &anchor_descriptors);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut writer = csv::Writer::from_path(output_dir.join("topology-hypothesis-summary.csv"))?;
    writer.write_record([
        "topology_source",
        "a",
        "b",
        "edge_accepted",
        "topology_anchor_confirmed",
        "accepted_rank",
        "accepted_combined_score",
        "accepted_hard_weighted",
        "accepted_anchor_matches",
        "accepted_anchor_weighted",
        "accepted_angle_deg",
        "accepted_tx",
        "accepted_ty",
        "best_combined_rank",
        "best_combined_score",
        "combined_score_delta",
        "best_combined_inliers",
        "best_combined_avg_hamming",
        "best_combined_residual_rms",
        "best_combined_orientation_rms_deg",
        "best_combined_pair_distance_rms",
        "best_combined_angle_deg",
        "best_combined_tx",
        "best_combined_ty",
        "best_combined_hard_weighted",
        "best_combined_anchor_matches",
        "best_combined_anchor_weighted",
        "best_combined_topology_support",
        "best_combined_ending_support",
        "best_combined_bifurcation_support",
        "best_combined_gap_support",
        "best_combined_ordinary_endpoint_support",
    ])?;
    for edge in ordered {
        let tentative =
            match_features(&frames[edge.a].features, &frames[edge.b].features, matching);
        let ransac = ransac_similarity(
            &frames[edge.a].features,
            &frames[edge.b].features,
            &tentative,
            measurement.ransac_error,
        );
        let accepted_stats = topology_hypothesis_stats(
            &evidence,
            &anchors_by_frame,
            edge.a,
            edge.b,
            edge.transform_ab,
            config,
        );
        let accepted_rank = ransac
            .hypotheses
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| {
                transform_similarity_error(edge.transform_ab, left.transform).total_cmp(
                    &transform_similarity_error(edge.transform_ab, right.transform),
                )
            })
            .map_or(0, |(rank, _)| rank + 1);
        let best = ransac
            .hypotheses
            .iter()
            .enumerate()
            .map(|(rank, hypothesis)| {
                let stats = topology_hypothesis_stats(
                    &evidence,
                    &anchors_by_frame,
                    edge.a,
                    edge.b,
                    hypothesis.transform,
                    config,
                );
                (rank + 1, hypothesis, stats)
            })
            .max_by(|left, right| {
                left.2
                    .topology_combined_weighted_support
                    .total_cmp(&right.2.topology_combined_weighted_support)
                    .then_with(|| left.1.inliers.len().cmp(&right.1.inliers.len()))
                    .then_with(|| left.1.quality.total_cmp(&right.1.quality))
            });
        if let Some((best_rank, best_hypothesis, best_stats)) = best {
            let best_avg_hamming = average_hamming_distance(
                &frames[edge.a].features,
                &frames[edge.b].features,
                &best_hypothesis.inliers,
            );
            writer.write_record([
                topology_feature_source_name(source).to_owned(),
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted).to_owned(),
                yes_no(edge.topology_anchor_confirmed).to_owned(),
                accepted_rank.to_string(),
                format!("{:.4}", accepted_stats.topology_combined_weighted_support),
                accepted_stats.topology_weighted_support.to_string(),
                accepted_stats.anchor_descriptor_matches.to_string(),
                format!("{:.4}", accepted_stats.anchor_descriptor_weighted_support),
                format!("{:.2}", edge.transform_ab.angle.to_degrees()),
                format!("{:.2}", edge.transform_ab.tx),
                format!("{:.2}", edge.transform_ab.ty),
                best_rank.to_string(),
                format!("{:.4}", best_stats.topology_combined_weighted_support),
                format!(
                    "{:.4}",
                    best_stats.topology_combined_weighted_support
                        - accepted_stats.topology_combined_weighted_support
                ),
                best_hypothesis.inliers.len().to_string(),
                format!("{:.2}", best_avg_hamming),
                format!("{:.2}", best_hypothesis.residual_rms),
                format!("{:.2}", best_hypothesis.orientation_rms_degrees),
                format!("{:.2}", best_hypothesis.pair_distance_rms),
                format!("{:.2}", best_hypothesis.transform.angle.to_degrees()),
                format!("{:.2}", best_hypothesis.transform.tx),
                format!("{:.2}", best_hypothesis.transform.ty),
                best_stats.topology_weighted_support.to_string(),
                best_stats.anchor_descriptor_matches.to_string(),
                format!("{:.4}", best_stats.anchor_descriptor_weighted_support),
                best_stats.topology_support.to_string(),
                best_stats.ending_support.to_string(),
                best_stats.bifurcation_support.to_string(),
                best_stats.gap_support.to_string(),
                best_stats.ordinary_endpoint_support.to_string(),
            ])?;
        } else {
            writer.write_record([
                topology_feature_source_name(source).to_owned(),
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted).to_owned(),
                yes_no(edge.topology_anchor_confirmed).to_owned(),
                accepted_rank.to_string(),
                format!("{:.4}", accepted_stats.topology_combined_weighted_support),
                accepted_stats.topology_weighted_support.to_string(),
                accepted_stats.anchor_descriptor_matches.to_string(),
                format!("{:.4}", accepted_stats.anchor_descriptor_weighted_support),
                format!("{:.2}", edge.transform_ab.angle.to_degrees()),
                format!("{:.2}", edge.transform_ab.tx),
                format!("{:.2}", edge.transform_ab.ty),
                "0".to_owned(),
                "0.0000".to_owned(),
                format!("{:.4}", -accepted_stats.topology_combined_weighted_support),
                "0".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "0.0000".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn transform_similarity_error(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    let angle_error = axial_angle_delta(first.angle, second.angle)
        .to_degrees()
        .abs();
    let translation_error = (first.tx - second.tx).hypot(first.ty - second.ty);
    angle_error + translation_error
}

fn finite_or_blank(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.2}")
    } else {
        String::new()
    }
}

fn append_hypothesis_inliers(
    writer: &mut csv::Writer<std::fs::File>,
    first_index: usize,
    second_index: usize,
    rank: usize,
    first: &[Feature],
    second: &[Feature],
    hypothesis: &RansacHypothesis,
) -> AppResult<()> {
    for (match_index, inlier) in hypothesis.inliers.iter().enumerate() {
        let first_feature = &first[inlier.a];
        let second_feature = &second[inlier.b];
        let (predicted_x, predicted_y) = hypothesis
            .transform
            .transform_point(first_feature.x as f64, first_feature.y as f64);
        let residual =
            (predicted_x - second_feature.x as f64).hypot(predicted_y - second_feature.y as f64);
        writer.write_record([
            frame_name(first_index),
            frame_name(second_index),
            rank.to_string(),
            match_index.to_string(),
            inlier.a.to_string(),
            inlier.b.to_string(),
            format!("{:.2}", inlier.distance),
            first_feature.x.to_string(),
            first_feature.y.to_string(),
            second_feature.x.to_string(),
            second_feature.y.to_string(),
            format!("{:.2}", predicted_x),
            format!("{:.2}", predicted_y),
            format!("{:.2}", residual),
        ])?;
    }
    Ok(())
}
