use super::*;

pub(in crate::frames) fn write_frame_topology_comparison_report(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let evidence = frame_topology_evidence(frames, source);
    let config = topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors_for(&evidence);
    let anchors_by_frame = topology_anchors_by_item(frames.len(), &anchor_descriptors);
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

    let mut writer = csv::Writer::from_path(output_dir.join("topology-comparison.csv"))?;
    writer.write_record([
        "topology_source",
        "category",
        "a",
        "b",
        "accepted",
        "base_accepted",
        "topology_anchor_confirmed",
        "inliers",
        "avg_hamming",
        "residual_rms",
        "orientation_rms_deg",
        "pair_distance_rms",
        "angle_deg",
        "tx",
        "ty",
        "topology_weighted_support",
        "topology_combined_weighted_support",
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
    ])?;
    for (edge, stats) in &scored {
        let category = topology_comparison_category(edge, stats);
        writer.write_record([
            topology_feature_source_name(source).to_owned(),
            category.to_owned(),
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted).to_owned(),
            yes_no(edge.base_accepted).to_owned(),
            yes_no(edge.topology_anchor_confirmed).to_owned(),
            edge.inliers.to_string(),
            format!("{:.2}", edge.average_hamming),
            format!("{:.2}", edge.residual_rms),
            format!("{:.2}", edge.orientation_rms_degrees),
            format!("{:.2}", edge.pair_distance_rms),
            format!("{:.2}", edge.transform_ab.angle.to_degrees()),
            format!("{:.2}", edge.transform_ab.tx),
            format!("{:.2}", edge.transform_ab.ty),
            stats.topology_weighted_support.to_string(),
            format!("{:.4}", stats.topology_combined_weighted_support),
            stats.anchor_descriptor_matches.to_string(),
            format!("{:.4}", stats.anchor_descriptor_weighted_support),
        ])?;
    }
    writer.flush()?;

    let mut markdown = format!(
        "# Topology comparison\n\nThis report ranks descriptor pair transforms by the diagnostic combined topology score.\n\nActive topology source: `{}`.\n\n",
        topology_feature_source_name(source)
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

pub(in crate::frames) fn write_frame_report(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
    topology_polarity: TopologyPolarity,
    topology_thinning: TopologyThinningChoice,
    topology_thinning_scale: usize,
    topology_feature_source: TopologyFeatureSource,
    contact_blob_promotion_enabled: bool,
) -> AppResult<()> {
    let components = connected_components(frames.len(), edges);
    let placed = poses.iter().filter(|pose| pose.is_some()).count();
    let mean_foreground = frames
        .iter()
        .map(|frame| frame.foreground_coverage)
        .sum::<f64>()
        / frames.len().max(1) as f64;
    let contact_blob_promoted = edges
        .iter()
        .filter(|edge| {
            edge.accepted
                && edge.provisional
                && contact_blob_support_promotable(&contact_blob_support_summary(
                    frames,
                    edge.a,
                    edge.b,
                    edge.transform_ab,
                ))
        })
        .count();
    let mut report = format!(
        "FT9201 frame stitch report\n=========================\n\nevidence_mode: {}\ntopology_polarity: {}\ntopology_thinning: {}\ntopology_thinning_scale: {}\ntopology_feature_source: {}\npatch_size: {}x{}\nmosaic_render_scale: {}x\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\ncorroboration_candidates: {}\naccepted_edges: {}\ntopology_anchor_confirmed_edges: {}\ncontact_blob_promoted_edges: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\nmean_foreground_coverage: {:.4}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- hypothesis-pairwise.csv\n- hypothesis-inliers.csv\n- topology-events.csv\n- topology-endpoints.csv\n- ridgemap-topology-events.csv\n- ridgemap-topology-endpoints.csv\n- topology-soft.csv\n- topology-junctions.csv\n- topology-rejections.csv\n- topology-trace-junctions.csv\n- ridge-map-nodes.csv\n- ridge-map-courses.csv\n- topology-pairwise.csv\n- ridge-course-vectors.csv\n- ground-truth-pairwise.csv (when --ground-truth is provided)\n- ground-truth-ridge-flow.csv (when --ground-truth is provided)\n- ground-truth-report.md (when --ground-truth is provided)\n- patches/*.{{raw,pgm}}\n- preprocessed/*-foreground.pgm\n- preprocessed/*-normalized.pgm\n- preprocessed/*-gabor.pgm\n- descriptors/index.md\n- descriptors/flow.md\n- descriptors/<patch>/*.png\n- descriptors/flow/*.png\n- mosaic.pgm\n- mosaic-layers.tiff\n- mosaic-normalized.pgm\n- mosaic-gabor.pgm\n\nMosaic images are rendered on an upscaled diagnostic canvas with bilinear sampling for frame intensities and nearest-neighbour sampling for foreground masks. This improves visual quality only; descriptor matching and edge acceptance use the original frame geometry. `mosaic-layers.tiff` stores each placed raw-frame mosaic layer as a transparent RGBA TIFF page for inspection in image editors such as GIMP.\n\nTopology confirmation can promote a descriptor-only edge only when descriptor geometry is already sane and hard topology / hard-topology anchored ridge-flow descriptors agree. The stricter default path requires at least two anchored ridge-flow descriptor matches including one bifurcation; `--enable-combined-topology-promotion` enables an experimental combined hard-topology plus anchor-flow score gate. `--enable-contact-blob-promotion` enables an experimental near-miss descriptor-geometry gate using anchor-relative contact-blob constellations; promoted edges are marked provisional. Source pixels are not used for pair acceptance except by this explicit contact-blob experiment. RidgeMap-derived junctions/endpoints are the default hard topology source; `--use-legacy-topology` switches back to the legacy topology extractor. RidgeMap boundary exits remain diagnostic graph nodes and border-truncated endpoint evidence rather than hard ordinary endings.\n\nIf `--ground-truth` is supplied, manual patch-pair offsets are used only for reporting in `ground-truth-*` outputs; they do not affect matching, acceptance, or placement.\n",
        if edges
            .first()
            .is_some_and(|edge| edge.evidence_kind == EdgeEvidenceKind::ImageAssisted)
        {
            "image-assisted-legacy"
        } else {
            "descriptor-only"
        },
        topology_polarity_name(topology_polarity),
        topology_thinning_choice_name(topology_thinning),
        topology_thinning_scale,
        topology_feature_source_name(topology_feature_source),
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
        contact_blob_promoted,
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
    report.push_str(&format!(
        "\ncontact_blob_promotion: {}\n",
        yes_no(contact_blob_promotion_enabled)
    ));
    report = report.replace(
        "`--enable-contact-blob-promotion` enables an experimental near-miss descriptor-geometry gate",
        "Contact-blob promotion is enabled by default; `--disable-contact-blob-promotion` disables the experimental near-miss descriptor-geometry gate",
    );
    report = report.replace(
        "- hypothesis-inliers.csv\n",
        "- hypothesis-inliers.csv\n- topology-hypothesis-summary.csv\n- hypothesis-soft-matches.csv\n- hypothesis-soft-hard-matches.csv\n- hypothesis-endpoint-matches.csv\n- hypothesis-anchor-descriptor-matches.csv\n",
    );
    report = report.replace(
        "- patches.csv\n",
        "- patches.csv\n- meta-feature-map.csv\n- meta-feature-clusters.csv\n",
    );
    report = report.replace(
        "- meta-feature-map.csv\n",
        "- meta-feature-map.csv\n- meta-features/component-*/\n- meta-features/index.md\n- meta-features/index.html\n",
    );
    report = report.replace(
        "- topology-trace-junctions.csv\n- ridge-map-nodes.csv\n- ridge-map-courses.csv\n",
        "- topology-trace-junctions.csv\n- ridge-map-nodes.csv\n- ridge-map-courses.csv\n- topology-anchor-descriptors.csv\n- topology-anchor-pairwise.csv\n- topology-comparison.csv\n- topology-comparison.md\n",
    );
    report = report.replace(
        "- ridge-course-vectors.csv\n",
        "- ridge-course-vectors.csv\n- contact-blobs.csv\n- contact-blob-stability.csv\n",
    );
    report = report.replace(
        "- ground-truth-ridge-flow.csv (when --ground-truth is provided)\n",
        "- ground-truth-ridge-flow.csv (when --ground-truth is provided)\n- ground-truth-contact-blobs.csv (when --ground-truth is provided)\n",
    );
    report.push_str(&format!(
        "\ncontact_blob_extraction:\nmin_area_px: {}\nmax_blobs_per_mask: {}\n",
        crate::common::CONTACT_BLOB_MIN_AREA,
        crate::common::CONTACT_BLOB_MAX_PER_MASK,
    ));
    report.push_str(&program_arguments_report());
    fs::write(output_dir.join("frame-stitch-report.txt"), report)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_stitch_report(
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
    lines.extend([
        String::new(),
        "diagnostic outputs:".to_owned(),
        "- ridge-map-nodes.csv".to_owned(),
        "- ridge-map-courses.csv".to_owned(),
        "- descriptors/<patch>/topology-binary-cleaned.png".to_owned(),
        "- descriptors/<patch>/topology-skeleton.png".to_owned(),
        "- descriptors/<patch>/ridgemap-graph.png".to_owned(),
    ]);
    lines.push(program_arguments_report());
    fs::write(
        output_dir.join("stitch-report.txt"),
        lines.join("\n") + "\n",
    )?;
    Ok(())
}
