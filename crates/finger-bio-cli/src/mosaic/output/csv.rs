use super::*;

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

pub(in crate::mosaic) fn write_edges_csv(
    output: &Path,
    result: &SimulationResult,
) -> AppResult<()> {
    let (_, ids) = component_map(result.patches.len(), &result.edges);
    let mut edges: Vec<_> = result.edges.iter().collect();
    edges.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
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
        "angle_deg",
        "tx",
        "ty",
        "truth_overlap_ratio",
        "gt_angle_error_deg",
        "gt_translation_error",
    ])?;
    for edge in edges {
        let truth = result.ground_truth[edge.b]
            .inverse()
            .compose(result.ground_truth[edge.a]);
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
