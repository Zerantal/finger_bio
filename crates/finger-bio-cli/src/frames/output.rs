use super::*;

pub(super) fn write_frame_patches_csv(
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

pub(super) fn write_frame_topology_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from(
        "frame,event_index,kind,x,y,other_x,other_y,confidence,boundary_distance,directions_deg,gap_length\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{},{},{:.3},{:.2},{},{}\n",
                frame_name(frame_index),
                event_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event.confidence,
                event.boundary_distance,
                directions,
                event
                    .gap_length
                    .map_or_else(String::new, |value| format!("{value:.2}")),
            ));
        }
    }
    fs::write(output_dir.join("topology-events.csv"), csv)?;
    Ok(())
}

pub(super) fn write_frame_topology_endpoint_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from("frame,endpoint_index,class,x,y,outward_direction_deg,confidence\n");
    for (frame_index, frame) in frames.iter().enumerate() {
        for (endpoint_index, endpoint) in frame.topology_endpoints.iter().enumerate() {
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.1},{:.3}\n",
                frame_name(frame_index),
                endpoint_index,
                endpoint_class_name(endpoint.class),
                endpoint.x,
                endpoint.y,
                endpoint.outward_direction.to_degrees(),
                endpoint.confidence,
            ));
        }
    }
    fs::write(output_dir.join("topology-endpoints.csv"), csv)?;
    Ok(())
}

pub(super) fn write_frame_soft_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,event_index,kind,x,y,other_x,other_y,confidence,directions_deg,length,uncertainty_fraction\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology_soft.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{},{},{:.3},{},{:.2},{:.3}\n",
                frame_name(frame_index),
                event_index,
                soft_topology_kind_name(event.kind),
                event.x,
                event.y,
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event.confidence,
                directions,
                event.length,
                event.uncertainty_fraction,
            ));
        }
    }
    fs::write(output_dir.join("topology-soft.csv"), csv)?;
    Ok(())
}

pub(super) fn endpoint_class_name(class: RidgeEndpointClass) -> &'static str {
    match class {
        RidgeEndpointClass::Ordinary => "ordinary",
        RidgeEndpointClass::BorderTruncated => "border_truncated",
        RidgeEndpointClass::UncertaintyTruncated => "uncertainty_truncated",
    }
}

pub(super) fn soft_topology_kind_name(kind: SoftTopologyKind) -> &'static str {
    match kind {
        SoftTopologyKind::Continuation => "continuation",
        SoftTopologyKind::Junction => "junction",
        SoftTopologyKind::BranchAnomaly => "branch_anomaly",
    }
}

pub(super) fn write_frame_topology_junction_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,candidate_index,kind,x,y,confidence,boundary_distance,directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_junction_candidates.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.3},{:.2},{}\n",
                frame_name(frame_index),
                candidate_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event.confidence,
                event.boundary_distance,
                directions,
            ));
        }
    }
    fs::write(output_dir.join("topology-junctions.csv"), csv)?;
    Ok(())
}

pub(super) fn write_frame_topology_rejection_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,rejection_index,reason,seed_x,seed_y,anchor_x,anchor_y,confidence,foreground_confidence,boundary_distance,raw_branch_count,sustained_branch_count,raw_branch_lengths,raw_branch_directions_deg,sustained_branch_lengths,sustained_branch_directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (rejection_index, rejection) in frame.topology_junction_rejections.iter().enumerate() {
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.1},{:.1},{:.3},{:.3},{:.2},{},{},{},{},{},{}\n",
                frame_name(frame_index),
                rejection_index,
                topology_junction_rejection_reason_name(rejection.reason),
                rejection.seed_x,
                rejection.seed_y,
                rejection.x,
                rejection.y,
                rejection.confidence,
                rejection.foreground_confidence,
                rejection.boundary_distance,
                rejection.raw_branch_count,
                rejection.sustained_branch_count,
                format_float_list(&rejection.raw_branch_lengths),
                format_angle_list(&rejection.raw_branch_directions),
                format_float_list(&rejection.sustained_branch_lengths),
                format_angle_list(&rejection.sustained_branch_directions),
            ));
        }
    }
    fs::write(output_dir.join("topology-rejections.csv"), csv)?;
    Ok(())
}

pub(super) fn write_frame_topology_trace_junction_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,candidate_index,kind,x,y,confidence,boundary_distance,directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_trace_junction_candidates.iter().enumerate()
        {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.3},{:.2},{}\n",
                frame_name(frame_index),
                candidate_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event.confidence,
                event.boundary_distance,
                directions,
            ));
        }
    }
    fs::write(output_dir.join("topology-trace-junctions.csv"), csv)?;
    Ok(())
}

pub(super) fn write_frame_topology_anchor_descriptor_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let descriptors = frame_topology_anchor_descriptors(frames);
    let mut csv = String::from(
        "frame,anchor_index,kind,x,y,reference_direction_deg,confidence,branch_directions_deg,valid_cells,mean_coherence,cells_dx,cells_dy,cells_relative_orientation_deg,cells_coherence,cells_valid\n",
    );
    for descriptor in &descriptors {
        let valid_cells = descriptor.cells.iter().filter(|cell| cell.valid).count();
        let mean_coherence = descriptor
            .cells
            .iter()
            .filter(|cell| cell.valid)
            .map(|cell| cell.coherence)
            .sum::<f64>()
            / valid_cells.max(1) as f64;
        csv.push_str(&format!(
            "{},{},{},{:.1},{:.1},{:.1},{:.3},{},{},{:.3},{},{},{},{},{}\n",
            frame_name(descriptor.frame),
            descriptor.anchor_index,
            topology_anchor_kind_name(descriptor.kind),
            descriptor.x,
            descriptor.y,
            descriptor.reference_direction.to_degrees(),
            descriptor.confidence,
            format_angle_list(&descriptor.branch_directions),
            valid_cells,
            mean_coherence,
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dx)
                    .collect::<Vec<_>>()
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dy)
                    .collect::<Vec<_>>()
            ),
            format_angle_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.relative_orientation)
                    .collect::<Vec<_>>()
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.coherence)
                    .collect::<Vec<_>>()
            ),
            descriptor
                .cells
                .iter()
                .map(|cell| if cell.valid { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(";"),
        ));
    }
    fs::write(output_dir.join("topology-anchor-descriptors.csv"), csv)?;
    Ok(())
}

pub(super) fn write_frame_topology_anchor_pairwise_csv(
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

pub(super) fn write_frame_topology_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let config = frame_topology_promotion_config();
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

pub(super) fn write_frame_topology_comparison_report(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let evidence = frame_topology_evidence(frames);
    let config = frame_topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors(&evidence, config);
    let anchors_by_frame = topology_anchors_by_patch(frames.len(), &anchor_descriptors);
    let mut scored = edges
        .iter()
        .map(|edge| {
            let stats = topology_hypothesis_stats(
                &evidence,
                &anchors_by_frame,
                edge.a,
                edge.b,
                edge.transform_ab,
                config,
            );
            (edge, stats)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|left, right| {
        right
            .1
            .topology_combined_weighted_support
            .total_cmp(&left.1.topology_combined_weighted_support)
    });

    let mut csv = String::from(
        "category,a,b,accepted,base_accepted,topology_anchor_confirmed,inliers,avg_hamming,residual_rms,orientation_rms_deg,pair_distance_rms,angle_deg,tx,ty,topology_weighted_support,topology_combined_weighted_support,anchor_descriptor_matches,anchor_descriptor_weighted_support\n",
    );
    for (edge, stats) in &scored {
        let category = topology_comparison_category(edge, stats);
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.4},{},{:.4}\n",
            category,
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.topology_anchor_confirmed),
            edge.inliers,
            edge.average_hamming,
            edge.residual_rms,
            edge.orientation_rms_degrees,
            edge.pair_distance_rms,
            edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx,
            edge.transform_ab.ty,
            stats.topology_weighted_support,
            stats.topology_combined_weighted_support,
            stats.anchor_descriptor_matches,
            stats.anchor_descriptor_weighted_support,
        ));
    }
    fs::write(output_dir.join("topology-comparison.csv"), csv)?;

    let mut markdown = String::from(
        "# Topology comparison\n\nThis report ranks descriptor pair transforms by the diagnostic combined topology score.\n\n",
    );
    markdown.push_str("## Top rejected edges by combined topology score\n\n");
    append_topology_comparison_table(
        &mut markdown,
        scored
            .iter()
            .filter(|(edge, stats)| {
                !edge.accepted && stats.topology_combined_weighted_support > 0.0
            })
            .take(15),
    );
    markdown.push_str("\n## Accepted edges with zero combined topology support\n\n");
    append_topology_comparison_table(
        &mut markdown,
        scored
            .iter()
            .filter(|(edge, stats)| {
                edge.accepted && stats.topology_combined_weighted_support <= 0.0
            })
            .take(15),
    );
    markdown.push_str("\n## Topology-promoted accepted edges\n\n");
    append_topology_comparison_table(
        &mut markdown,
        scored
            .iter()
            .filter(|(edge, _)| {
                edge.accepted && edge.topology_anchor_confirmed && !edge.base_accepted
            })
            .take(15),
    );
    fs::write(output_dir.join("topology-comparison.md"), markdown)?;
    Ok(())
}

fn topology_comparison_category(
    edge: &MosaicEdge,
    stats: &TopologyHypothesisStats,
) -> &'static str {
    if edge.accepted && edge.topology_anchor_confirmed && !edge.base_accepted {
        "topology_promoted_accepted"
    } else if edge.accepted && stats.topology_combined_weighted_support <= 0.0 {
        "accepted_without_topology"
    } else if !edge.accepted && stats.topology_combined_weighted_support > 0.0 {
        "rejected_with_topology"
    } else if edge.accepted {
        "accepted_with_topology"
    } else {
        "rejected_without_topology"
    }
}

fn append_topology_comparison_table<'a>(
    markdown: &mut String,
    rows: impl Iterator<Item = &'a (&'a MosaicEdge, TopologyHypothesisStats)>,
) {
    markdown.push_str("| pair | accepted | base | topology promoted | inliers | combined | hard | anchor | angle | tx | ty |\n");
    markdown
        .push_str("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    let mut count = 0;
    for (edge, stats) in rows {
        count += 1;
        markdown.push_str(&format!(
            "| {}↔{} | {} | {} | {} | {} | {:.4} | {} | {:.4} | {:.2} | {:.2} | {:.2} |\n",
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.topology_anchor_confirmed),
            edge.inliers,
            stats.topology_combined_weighted_support,
            stats.topology_weighted_support,
            stats.anchor_descriptor_weighted_support,
            edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx,
            edge.transform_ab.ty,
        ));
    }
    if count == 0 {
        markdown.push_str("| _none_ |  |  |  |  |  |  |  |  |  |  |\n");
    }
}

pub(super) fn write_frame_pairwise_csv(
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

pub(super) fn write_frame_report(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
    topology_polarity: TopologyPolarity,
) -> AppResult<()> {
    let components = connected_components(frames.len(), edges);
    let placed = poses.iter().filter(|pose| pose.is_some()).count();
    let mean_foreground = frames
        .iter()
        .map(|frame| frame.foreground_coverage)
        .sum::<f64>()
        / frames.len().max(1) as f64;
    let mut report = format!(
        "FT9201 frame stitch report\n=========================\n\nevidence_mode: {}\ntopology_polarity: {}\npatch_size: {}x{}\nmosaic_render_scale: {}x\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\ncorroboration_candidates: {}\naccepted_edges: {}\ntopology_anchor_confirmed_edges: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\nmean_foreground_coverage: {:.4}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- hypothesis-pairwise.csv\n- hypothesis-inliers.csv\n- topology-events.csv\n- topology-endpoints.csv\n- topology-soft.csv\n- topology-junctions.csv\n- topology-rejections.csv\n- topology-trace-junctions.csv\n- topology-pairwise.csv\n- patches/*.{{raw,pgm}}\n- preprocessed/*-foreground.pgm\n- preprocessed/*-normalized.pgm\n- preprocessed/*-gabor.pgm\n- descriptors/index.md\n- descriptors/flow.md\n- descriptors/<patch>/*.png\n- descriptors/flow/*.png\n- mosaic.pgm\n- mosaic-layers.tiff\n- mosaic-normalized.pgm\n- mosaic-gabor.pgm\n\nMosaic images are rendered on an upscaled diagnostic canvas with bilinear sampling for frame intensities and nearest-neighbour sampling for foreground masks. This improves visual quality only; descriptor matching and edge acceptance use the original frame geometry. `mosaic-layers.tiff` stores each placed raw-frame mosaic layer as a transparent RGBA TIFF page for inspection in image editors such as GIMP.\n\nTopology confirmation can promote a descriptor-only edge only when descriptor geometry is already sane and hard topology / hard-topology anchored ridge-flow descriptors agree. The stricter default path requires at least two anchored ridge-flow descriptor matches including one bifurcation; `--enable-combined-topology-promotion` enables an experimental combined hard-topology plus anchor-flow score gate. Source pixels are not used for pair acceptance.\n\nNo ground-truth patch positions are known for real captured frames, so this report omits placement error metrics.\n",
        if edges
            .first()
            .is_some_and(|edge| edge.evidence_kind == EdgeEvidenceKind::ImageAssisted)
        {
            "image-assisted-legacy"
        } else {
            "descriptor-only"
        },
        topology_polarity_name(topology_polarity),
        WIDTH,
        HEIGHT,
        FRAME_STITCH_MOSAIC_RENDER_SCALE,
        frames.len(),
        placed,
        edges.len(),
        edges.iter().filter(|edge| edge.base_accepted).count(),
        edges
            .iter()
            .filter(|edge| edge.descriptor_corroboration_candidate)
            .count(),
        edges.iter().filter(|edge| edge.accepted).count(),
        edges
            .iter()
            .filter(|edge| edge.topology_anchor_confirmed)
            .count(),
        edges.iter().filter(|edge| edge.provisional).count(),
        edges.iter().filter(|edge| edge.cycle_confirmed).count(),
        edges.iter().filter(|edge| edge.expanded).count(),
        components.len(),
        components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        components.first().map_or(0, Vec::len),
        mean_foreground,
    );
    report = report.replace(
        "- hypothesis-inliers.csv\n",
        "- hypothesis-inliers.csv\n- topology-hypothesis-summary.csv\n- hypothesis-soft-matches.csv\n- hypothesis-endpoint-matches.csv\n- hypothesis-anchor-descriptor-matches.csv\n",
    );
    report = report.replace(
        "- topology-trace-junctions.csv\n",
        "- topology-trace-junctions.csv\n- topology-anchor-descriptors.csv\n- topology-anchor-pairwise.csv\n- topology-comparison.csv\n- topology-comparison.md\n",
    );
    report.push_str(&program_arguments_report());
    fs::write(output_dir.join("frame-stitch-report.txt"), report)?;
    Ok(())
}

pub(super) fn write_frame_stitch_report(
    output_dir: &Path,
    _frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut lines = vec![
        "FT9201 enrollment stitch report".to_owned(),
        String::new(),
        "Graph-based feature matching over captured frames.".to_owned(),
        "Accepted edges are listed in descending score order.".to_owned(),
        String::new(),
        "a b score inliers corr tx ty angle placed_a placed_b".to_owned(),
    ];
    for edge in accepted {
        lines.push(format!(
            "{} {} {:.2} {} {:.4} {:+.2} {:+.2} {:+.2} {} {}",
            frame_name(edge.a),
            frame_name(edge.b),
            edge.score,
            edge.inliers,
            edge.overlap_correlation,
            edge.transform_ab.tx,
            edge.transform_ab.ty,
            edge.transform_ab.angle.to_degrees(),
            yes_no(poses[edge.a].is_some()),
            yes_no(poses[edge.b].is_some()),
        ));
    }
    lines.push(program_arguments_report());
    fs::write(
        output_dir.join("stitch-report.txt"),
        lines.join("\n") + "\n",
    )?;
    Ok(())
}

pub(super) fn write_frame_expansion_diagnostics(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let config = EdgeAcceptanceConfig::default();
    let (components, ids) = frame_component_map(frames.len(), edges);
    let mut csv = String::from(
        "component_id,component_members,target_patch,total_predictions,best_cluster_size,best_cluster_score,best_cluster_mean_x,best_cluster_mean_y,best_cluster_mean_angle_deg,cluster_failures,support_edges\n",
    );
    let mut text = vec![
        "FT9201 frame-stitch expansion diagnostics".to_owned(),
        String::new(),
        "For each accepted component, this report shows which outside frames are being".to_owned(),
        "predicted by crossing edges, and how tightly those predicted poses cluster.".to_owned(),
        String::new(),
    ];

    for (component_index, component) in components.iter().enumerate() {
        if component.len() < 2 {
            continue;
        }
        let component_id = component_index + 1;
        let members = component
            .iter()
            .map(|index| frame_name(*index))
            .collect::<Vec<_>>();
        text.push(format!("component {}: {}", component_id, members.join(" ")));
        let mut grouped: Vec<(usize, Vec<ExpansionPrediction>)> = Vec::new();
        for outside in 0..frames.len() {
            if ids[outside] == component_id {
                continue;
            }
            let mut predictions = Vec::new();
            for (edge_index, edge) in edges.iter().enumerate() {
                let a_inside = ids[edge.a] == component_id;
                let b_inside = ids[edge.b] == component_id;
                if a_inside == b_inside {
                    continue;
                }
                let known = if a_inside { edge.a } else { edge.b };
                let target = if a_inside { edge.b } else { edge.a };
                if target != outside {
                    continue;
                }
                if let Some(known_pose) = poses[known]
                    && let Some(prediction_pose) = predicted_outside_pose(edge, known, known_pose)
                {
                    predictions.push(ExpansionPrediction {
                        edge_index,
                        known,
                        outside,
                        pose: prediction_pose,
                    });
                }
            }
            if !predictions.is_empty() {
                grouped.push((outside, predictions));
            }
        }
        grouped.sort_by(|left, right| {
            let left_cluster = best_prediction_cluster(&left.1, config);
            let right_cluster = best_prediction_cluster(&right.1, config);
            right_cluster.len().cmp(&left_cluster.len()).then_with(|| {
                cluster_score(&right_cluster, edges).total_cmp(&cluster_score(&left_cluster, edges))
            })
        });

        for (outside, predictions) in grouped {
            let best_cluster = best_prediction_cluster(&predictions, config);
            let cluster_pose = mean_prediction_pose(&best_cluster);
            let support_edges = best_cluster
                .iter()
                .map(|prediction| {
                    let edge = &edges[prediction.edge_index];
                    format!(
                        "{}:{}->{} inliers={} corr={:.4} hamming={:.2} overlap={:.3} accepted={} relaxed={} fail={}",
                        prediction.edge_index,
                        frame_name(prediction.known),
                        frame_name(prediction.outside),
                        edge.inliers,
                        edge.overlap_correlation,
                        edge.average_hamming,
                        edge.overlap_ratio,
                        yes_no(edge.accepted),
                        yes_no(edge.relaxed_accepted),
                        edge_failure_reasons(edge, config),
                    )
                })
                .collect::<Vec<_>>();
            let score = cluster_score(&best_cluster, edges);
            let cluster_failures = cluster_failure_reasons(&best_cluster, edges, config);
            csv.push_str(&format!(
                "{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{},{}\n",
                component_id,
                csv_escape(&members.join(" ")),
                frame_name(outside),
                predictions.len(),
                best_cluster.len(),
                score,
                cluster_pose.tx,
                cluster_pose.ty,
                cluster_pose.angle.to_degrees(),
                csv_escape(&cluster_failures),
                csv_escape(&support_edges.join(" | ")),
            ));
            text.push(format!(
                "  target {}: predictions={} best_cluster={} score={:.2} mean_pose=({:.2},{:.2},{:.2}deg) fail={}",
                frame_name(outside),
                predictions.len(),
                best_cluster.len(),
                score,
                cluster_pose.tx,
                cluster_pose.ty,
                cluster_pose.angle.to_degrees(),
                cluster_failures,
            ));
            for prediction in best_cluster {
                let edge = &edges[prediction.edge_index];
                text.push(format!(
                    "    via {} edge[{}]: inliers={} corr={:.4} hamming={:.2} overlap={:.3} tx={:+.2} ty={:+.2} angle={:+.2} fail={}",
                    frame_name(prediction.known),
                    prediction.edge_index,
                    edge.inliers,
                    edge.overlap_correlation,
                    edge.average_hamming,
                    edge.overlap_ratio,
                    prediction.pose.tx,
                    prediction.pose.ty,
                    prediction.pose.angle.to_degrees(),
                    edge_failure_reasons(edge, config),
                ));
            }
        }
        text.push(String::new());
    }

    fs::write(output_dir.join("expansion-diagnostics.csv"), csv)?;
    fs::write(
        output_dir.join("expansion-diagnostics.txt"),
        text.join("\n") + "\n",
    )?;
    Ok(())
}

pub(super) fn write_frame_acceptance_diagnostics(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    measurement: &EdgeMeasurementConfig,
    acceptance: EdgeAcceptanceConfig,
) -> AppResult<()> {
    let mut diagnostics = vec![
        "FT9201 Frame Stitching Diagnostics".to_owned(),
        "=".repeat(50),
        String::new(),
        "MEASUREMENT THRESHOLDS".to_owned(),
        format!("  min_inliers: {}", measurement.min_inliers),
        format!("  min_correlation: {:.3}", measurement.min_correlation),
        format!("  min_geometry: {:.1}", measurement.min_geometry),
        format!("  min_neighbor: {:.2}", measurement.min_neighbor),
        format!("  min_spread: {:.1}", measurement.min_spread),
        format!("  ransac_error: {:.1}", measurement.ransac_error),
        format!(
            "  max_orientation_rms_degrees: {:.2}",
            measurement.max_orientation_rms_degrees
        ),
        format!(
            "  max_pair_distance_rms: {:.2}",
            measurement.max_pair_distance_rms
        ),
        format!(
            "  corroboration_max_orientation_rms_degrees: {:.2}",
            measurement.corroboration_max_orientation_rms_degrees
        ),
        format!(
            "  corroboration_max_pair_distance_rms: {:.2}",
            measurement.corroboration_max_pair_distance_rms
        ),
        String::new(),
        "ACCEPTANCE THRESHOLDS".to_owned(),
        format!("  base_min_inliers: {}", acceptance.base_min_inliers),
        format!(
            "  base_min_correlation: {:.3}",
            acceptance.base_min_correlation
        ),
        format!(
            "  promote_min_correlation: {:.3}",
            acceptance.promote_min_correlation
        ),
        format!(
            "  expand_min_correlation: {:.3}",
            acceptance.expand_min_correlation
        ),
        String::new(),
        "FRAME FEATURE STATISTICS".to_owned(),
    ];

    for (idx, frame) in frames.iter().enumerate() {
        let features_refs: Vec<_> = frame.features.iter().collect();
        diagnostics.push(format!(
            "  {} features: {}, cells_4x5: {}/20, spread: {:.1}, foreground: {:.2}%",
            frame_name(idx),
            frame.features.len(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5),
            feature_spread(&features_refs),
            frame.foreground_coverage * 100.0
        ));
    }

    diagnostics.push(String::new());
    diagnostics.push("EDGE EVALUATION SUMMARY".to_owned());
    diagnostics.push(format!(
        "  Total edges: {}, Base accepted: {}, Accepted: {}, Provisional: {}",
        edges.len(),
        edges.iter().filter(|e| e.base_accepted).count(),
        edges.iter().filter(|e| e.accepted).count(),
        edges.iter().filter(|e| e.provisional).count()
    ));
    diagnostics.push(String::new());
    diagnostics.push("EDGE DETAILS (sorted by score)".to_owned());
    diagnostics.push("---".repeat(40));

    let mut sorted_edges = edges.iter().collect::<Vec<_>>();
    sorted_edges.sort_by(|a, b| b.score.total_cmp(&a.score));

    for (rank, edge) in sorted_edges.iter().enumerate() {
        let status = match (edge.accepted, edge.provisional, edge.expanded) {
            (true, _, _) => "ACCEPTED",
            (_, true, _) => "PROVISIONAL",
            (_, _, true) => "EXPANDED",
            _ => "REJECTED",
        };

        diagnostics.push(String::new());
        diagnostics.push(format!(
            "{:3}. {} vs {} | score: {:.2} | status: {}",
            rank + 1,
            frame_name(edge.a),
            frame_name(edge.b),
            edge.score,
            status
        ));
        diagnostics.push(format!(
            "     inliers: {} | hamming: {:.2} | spectral: {:.4} | residual: {:.2}",
            edge.inliers, edge.average_hamming, edge.average_spectral, edge.residual_rms
        ));
        diagnostics.push(format!(
            "     spread: {:.2} | geometry: {:.2} | neighbor: {:.3} | overlap_ratio: {:.3}",
            edge.inlier_spread, edge.geometry_score, edge.neighbor_consistency, edge.overlap_ratio
        ));
        diagnostics.push(format!(
            "     corr: {:.4} | pixels: {} | transform: ({:+.2}, {:+.2}) @ {:.1}°",
            edge.overlap_correlation,
            edge.overlap_pixels,
            edge.transform_ab.tx,
            edge.transform_ab.ty,
            edge.transform_ab.angle.to_degrees()
        ));

        if !edge.accepted {
            let mut violations = Vec::new();
            if edge.inliers < acceptance.base_min_inliers {
                violations.push(format!(
                    "base_inliers: {} < {}",
                    edge.inliers, acceptance.base_min_inliers
                ));
            }
            if edge.evidence_kind == EdgeEvidenceKind::ImageAssisted
                && edge.overlap_correlation < acceptance.base_min_correlation
                && !edge.relaxed_accepted
            {
                violations.push(format!(
                    "base_corr: {:.4} < {:.3}",
                    edge.overlap_correlation, acceptance.base_min_correlation
                ));
            }
            if edge.geometry_score < acceptance.min_geometry {
                violations.push(format!(
                    "geometry: {:.2} < {:.1}",
                    edge.geometry_score, acceptance.min_geometry
                ));
            }
            if edge.neighbor_consistency < acceptance.min_neighbor {
                violations.push(format!(
                    "neighbor: {:.3} < {:.2}",
                    edge.neighbor_consistency, acceptance.min_neighbor
                ));
            }

            if violations.is_empty() {
                diagnostics.push(
                    "     REASON: Other (graph structure, cycle, or expansion logic)".to_owned(),
                );
            } else {
                diagnostics.push(format!("     VIOLATIONS: {}", violations.join(" | ")));
            }
        }
    }

    diagnostics.push(String::new());
    diagnostics.push("CONNECTIVITY ANALYSIS".to_owned());
    diagnostics.push("---".repeat(40));

    for idx in 0..frames.len() {
        let connections: Vec<_> = edges
            .iter()
            .filter(|e| (e.a == idx || e.b == idx) && e.accepted)
            .map(|e| if e.a == idx { e.b } else { e.a })
            .collect();
        if connections.is_empty() {
            diagnostics.push(format!(
                "  {} has NO accepted connections (isolated)",
                frame_name(idx)
            ));
        } else {
            diagnostics.push(format!(
                "  {} connects to: {}",
                frame_name(idx),
                connections
                    .iter()
                    .map(|c| frame_name(*c))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    fs::write(
        output_dir.join("frame-stitch-diagnostics.txt"),
        diagnostics.join("\n"),
    )?;
    Ok(())
}
