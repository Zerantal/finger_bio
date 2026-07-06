use super::*;

pub(in crate::frames) fn write_frame_patches_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let (components, ids) = frame_component_map(frames.len(), edges);
    let mut csv = String::from(
        "patch,component_id,component_size,source_image,features,feature_cells_4x5,foreground_coverage,estimated,x,y,rotation_deg\n",
    );
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        let pose = poses[index];
        let component_id = ids[index];
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.4},{},{},{},{}\n",
            name,
            component_id,
            components[component_id.saturating_sub(1)].len(),
            csv_escape(&frame.path.display().to_string()),
            frame.features.len(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5),
            frame.foreground_coverage,
            yes_no(pose.is_some()),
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
        ));
    }
    fs::write(output_dir.join("patches.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_anchor_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let mut csv = String::from(
        "a,b,edge_accepted,topology_anchor_confirmed,anchor_descriptor_matches,anchor_descriptor_weighted_support,mean_anchor_descriptor_position_error,mean_anchor_descriptor_direction_error_deg,mean_anchor_descriptor_distance_deg\n",
    );
    for edge in edges {
        let support = topology_anchor_transform_support(
            &anchors_by_frame[edge.a],
            &anchors_by_frame[edge.b],
            edge.transform_ab,
            6.0,
            45.0_f64.to_radians(),
            35.0_f64.to_radians(),
        );
        csv.push_str(&format!(
            "{},{},{},{},{},{:.4},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.topology_anchor_confirmed),
            support.matches.len(),
            support.weighted_support,
            support.mean_position_error,
            support.mean_direction_error_degrees,
            support.mean_descriptor_distance_degrees,
        ));
    }
    fs::write(output_dir.join("topology-anchor-pairwise.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let config = topology_promotion_config();
    let mut csv = String::from(
        "a,b,edge_accepted,topology_anchor_confirmed,topology_support,topology_weighted_support,topology_combined_weighted_support,ending_support,bifurcation_support,gap_support,ordinary_endpoint_support,border_endpoint_matches,uncertain_endpoint_matches,mean_position_error,mean_endpoint_position_error,mean_endpoint_direction_error_deg,anchor_descriptor_matches,anchor_descriptor_weighted_support,mean_anchor_descriptor_position_error,mean_anchor_descriptor_direction_error_deg,mean_anchor_descriptor_distance_deg\n",
    );
    for edge in edges {
        let hard_support = topology_transform_support(
            &frames[edge.a].topology,
            &frames[edge.b].topology,
            edge.transform_ab,
            5.0,
        );
        let endpoint_support = endpoint_topology_transform_support(
            &frames[edge.a].topology_endpoints,
            &frames[edge.b].topology_endpoints,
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
        let topology_weighted = topology_weighted_support(
            hard_support.ending,
            hard_support.bifurcation,
            hard_support.gap,
            endpoint_support.ordinary_support,
        );
        let combined_weighted = topology_combined_weighted_support(
            topology_weighted,
            anchor_support.weighted_support,
            config,
        );
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.4},{},{},{},{},{},{},{:.2},{:.2},{:.2},{},{:.4},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.topology_anchor_confirmed),
            hard_support.ending
                + hard_support.bifurcation
                + hard_support.gap
                + endpoint_support.ordinary_support,
            topology_weighted,
            combined_weighted,
            hard_support.ending,
            hard_support.bifurcation,
            hard_support.gap,
            endpoint_support.ordinary_support,
            endpoint_support.border_matches,
            endpoint_support.uncertain_matches,
            hard_support.mean_position_error,
            endpoint_support.mean_position_error,
            endpoint_support.mean_direction_error_degrees,
            anchor_support.matches.len(),
            anchor_support.weighted_support,
            anchor_support.mean_position_error,
            anchor_support.mean_direction_error_degrees,
            anchor_support.mean_descriptor_distance_degrees,
        ));
    }
    fs::write(output_dir.join("topology-pairwise.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let (_, ids) = frame_component_map(frames.len(), edges);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut csv = String::from(
        "a,b,evidence_kind,descriptor_geometry_accepted,descriptor_corroboration_candidate,component_id,accepted,base_accepted,relaxed_accepted,topology_anchor_confirmed,provisional,cycle_confirmed,expanded,promotion_support,inliers,distinct_hypotheses,second_best_inliers,inlier_margin,hypothesis_score_margin,orientation_rms_deg,pair_distance_rms,avg_hamming,avg_spectral,residual_rms,inlier_spread,estimated_overlap_ratio,overlap_ncc,overlap_corr,overlap_pixels,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty\n",
    );
    for edge in ordered {
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        csv.push_str(&format!(
            "{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.4},{:.2},{:.2},{:.3},{:.4},{:.4},{},{:.3},{},{},{:.2},{:.2},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            edge.evidence_kind,
            yes_no(edge.descriptor_geometry_accepted),
            yes_no(edge.descriptor_corroboration_candidate),
            component,
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.relaxed_accepted),
            yes_no(edge.topology_anchor_confirmed),
            yes_no(edge.provisional),
            yes_no(edge.cycle_confirmed),
            yes_no(edge.expanded),
            edge.promotion_support,
            edge.inliers,
            edge.distinct_hypotheses,
            edge.second_best_inliers,
            edge.inlier_margin,
            edge.hypothesis_score_margin,
            edge.orientation_rms_degrees,
            edge.pair_distance_rms,
            edge.average_hamming,
            edge.average_spectral,
            edge.residual_rms,
            edge.inlier_spread,
            edge.overlap_ratio,
            edge.overlap_ncc,
            edge.overlap_correlation,
            edge.overlap_pixels,
            edge.neighbor_consistency,
            edge.neighbor_hits,
            edge.neighbor_total,
            edge.geometry_score,
            edge.score,
            edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx,
            edge.transform_ab.ty,
        ));
    }
    fs::write(output_dir.join("pairwise-matches.csv"), csv)?;
    Ok(())
}
