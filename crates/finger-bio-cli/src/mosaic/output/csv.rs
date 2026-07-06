use super::*;

pub(in crate::mosaic) fn write_patches_csv(
    output: &Path,
    result: &SimulationResult,
) -> AppResult<()> {
    let (components, ids) = component_map(result.patches.len(), &result.edges);
    let mut text = String::from(
        "patch,component_id,component_size,identity,source_image,center_x,center_y,rotation_deg,foreground_coverage,features,estimated,angle_error_deg,translation_error\n",
    );
    for patch in &result.patches {
        let index = patch.raw.index;
        let pose = result.poses[index];
        let component_id = ids[index];
        text.push_str(&format!(
            "{},{},{},{},{},{:.2},{:.2},{:.2},{:.4},{},{},{},{}\n",
            patch.raw.name,
            component_id,
            components[component_id - 1].len(),
            csv_escape(&patch.raw.identity),
            csv_escape(&patch.raw.source_path.display().to_string()),
            patch.raw.center_x,
            patch.raw.center_y,
            patch.raw.rotation_degrees,
            patch.foreground_coverage,
            patch.features.len(),
            if pose.is_some() { "yes" } else { "no" },
            pose.map(|value| format!(
                "{:.2}",
                transform_angle_error_degrees(value, result.ground_truth[index])
            ))
            .unwrap_or_default(),
            pose.map(|value| format!(
                "{:.2}",
                transform_translation_error(value, result.ground_truth[index])
            ))
            .unwrap_or_default(),
        ));
    }
    fs::write(output.join("patches.csv"), text)?;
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
    let mut text = String::from(
        "a,b,evidence_kind,descriptor_geometry_accepted,descriptor_corroboration_candidate,component_id,accepted,base_accepted,relaxed_accepted,provisional,cycle_confirmed,expanded,promotion_support,inliers,distinct_hypotheses,second_best_inliers,inlier_margin,hypothesis_score_margin,orientation_rms_deg,pair_distance_rms,avg_hamming,avg_spectral,residual_rms,inlier_spread,estimated_overlap_ratio,overlap_ncc,overlap_corr,overlap_pixels,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty,truth_overlap_ratio,gt_angle_error_deg,gt_translation_error\n",
    );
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
        text.push_str(&format!(
            "{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.4},{:.2},{:.2},{:.3},{:.4},{:.4},{},{:.3},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},{:.2}\n",
            result.patches[edge.a].raw.name,
            result.patches[edge.b].raw.name,
            edge.evidence_kind,
            yes_no(edge.descriptor_geometry_accepted),
            yes_no(edge.descriptor_corroboration_candidate),
            component,
            yes_no(edge.accepted), yes_no(edge.base_accepted), yes_no(edge.relaxed_accepted),
            yes_no(edge.provisional),
            yes_no(edge.cycle_confirmed), yes_no(edge.expanded), edge.promotion_support, edge.inliers,
            edge.distinct_hypotheses, edge.second_best_inliers, edge.inlier_margin,
            edge.hypothesis_score_margin,
            edge.orientation_rms_degrees, edge.pair_distance_rms,
            edge.average_hamming, edge.average_spectral, edge.residual_rms, edge.inlier_spread,
            edge.overlap_ratio, edge.overlap_ncc, edge.overlap_correlation, edge.overlap_pixels,
            edge.neighbor_consistency, edge.neighbor_hits, edge.neighbor_total,
            edge.geometry_score, edge.score, edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx, edge.transform_ab.ty,
            truth_overlap,
            transform_angle_error_degrees(edge.transform_ab, truth),
            transform_translation_error(edge.transform_ab, truth),
        ));
    }
    fs::write(output.join("pairwise-matches.csv"), text)?;
    Ok(())
}
