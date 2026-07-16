use super::*;

pub(in crate::mosaic) fn write_patch_corpus(
    output: &Path,
    result: &SimulationResult,
) -> AppResult<()> {
    let mut writer = ::csv::Writer::from_path(output.join("patch-corpus.csv"))?;
    writer.write_record([
        "index",
        "patch",
        "identity",
        "source_image",
        "center_x",
        "center_y",
        "rotation_deg",
        "raw_path",
    ])?;
    for patch in &result.patches {
        writer.write_record([
            patch.raw.index.to_string(),
            patch.raw.name.clone(),
            patch.raw.identity.clone(),
            patch.raw.source_path.display().to_string(),
            format!("{:.17}", patch.raw.center_x),
            format!("{:.17}", patch.raw.center_y),
            format!("{:.17}", patch.raw.rotation_degrees),
            format!("patches/{}.raw", patch.raw.name),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::mosaic) fn render_mosaic(
    patches: &[MosaicPatch],
    poses: &[Option<SimilarityTransform>],
) -> AppResult<GrayImage> {
    let mut corners = Vec::new();
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for (x, y) in [
            (0.0, 0.0),
            ((patch.raw.image.width() - 1) as f64, 0.0),
            (0.0, (patch.raw.image.height() - 1) as f64),
            (
                (patch.raw.image.width() - 1) as f64,
                (patch.raw.image.height() - 1) as f64,
            ),
        ] {
            corners.push(pose.transform_point(x, y));
        }
    }
    if corners.is_empty() {
        let dimensions = patches.first().map_or(
            ImageDimensions {
                width: 1,
                height: 1,
            },
            |patch| patch.raw.image.dimensions(),
        );
        return Ok(GrayImage::new(
            dimensions,
            vec![128; dimensions.pixel_count()],
        )?);
    }
    let min_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let min_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let max_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let max_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let width = (max_x - min_x + 1.0).max(1.0) as usize;
    let height = (max_y - min_y + 1.0).max(1.0) as usize;
    let mut sums = vec![0.0; width * height];
    let mut weights = vec![0.0; width * height];
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for y in 0..patch.raw.image.height() {
            for x in 0..patch.raw.image.width() {
                let point = pose.transform_point(x as f64, y as f64);
                let local_x = point.0 - min_x;
                let local_y = point.1 - min_y;
                let base_x = local_x.floor() as isize;
                let base_y = local_y.floor() as isize;
                let fraction_x = local_x - base_x as f64;
                let fraction_y = local_y - base_y as f64;
                let value = f64::from(patch.raw.image.pixels()[y * patch.raw.image.width() + x]);
                for (dx, x_weight) in [(0, 1.0 - fraction_x), (1, fraction_x)] {
                    for (dy, y_weight) in [(0, 1.0 - fraction_y), (1, fraction_y)] {
                        let output_x = base_x + dx;
                        let output_y = base_y + dy;
                        if output_x >= 0
                            && output_y >= 0
                            && output_x < width as isize
                            && output_y < height as isize
                        {
                            let index = output_y as usize * width + output_x as usize;
                            let weight = x_weight * y_weight;
                            sums[index] += value * weight;
                            weights[index] += weight;
                        }
                    }
                }
            }
        }
    }
    let pixels = sums
        .iter()
        .zip(weights)
        .map(|(sum, weight)| {
            if weight == 0.0 {
                128
            } else {
                clamp_u8(sum / weight)
            }
        })
        .collect();
    Ok(GrayImage::new(ImageDimensions { width, height }, pixels)?)
}

pub(in crate::mosaic) fn component_map(
    node_count: usize,
    edges: &[MosaicEdge],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let components = connected_components(node_count, edges);
    let mut ids = vec![0; node_count];
    for (component_index, component) in components.iter().enumerate() {
        for node in component {
            ids[*node] = component_index + 1;
        }
    }
    (components, ids)
}

pub(in crate::mosaic) fn write_report(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
    descriptor_visuals: bool,
) -> AppResult<()> {
    let components = connected_components(result.patches.len(), &result.edges);
    let estimated = result.poses.iter().flatten().count();
    let mut report = format!(
        "FT9201 mosaic simulation\n========================\n\npatch_size: {}x{}\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\ncorroboration_candidates: {}\naccepted_edges: {}\ntopology_anchor_confirmed_edges: {}\ncombined_topology_promotion: {}\ncontact_blob_promotion: {}\ntopology_feature_source: {}\ntopology_thinning: {}\ntopology_thinning_scale: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\ncomponent_sizes: {}\nsample_mode: {:?}\nmax_features: {}\njobs: {}\nruntime_s: {:.2}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- topology-promotions.csv\n- patches/*.{{raw,pgm}}\n- preprocessed/*-foreground.pgm\n- preprocessed/*-normalized.pgm\n- preprocessed/*-gabor.pgm\n- mosaic-ground-truth.pgm\n- mosaic-estimated.pgm\n",
        options.patch_width,
        options.patch_height,
        result.patches.len(),
        estimated,
        result.edges.len(),
        result
            .edges
            .iter()
            .filter(|edge| edge.base_accepted)
            .count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.descriptor_corroboration_candidate)
            .count(),
        result.edges.iter().filter(|edge| edge.accepted).count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.topology_anchor_confirmed)
            .count(),
        yes_no(options.enable_combined_topology_promotion),
        yes_no(!options.disable_contact_blob_promotion),
        if options.use_legacy_topology {
            "legacy"
        } else {
            "ridgemap"
        },
        topology_thinning_choice_name(options.topology_thinning),
        crate::common::DEFAULT_TOPOLOGY_THINNING_SCALE,
        result.edges.iter().filter(|edge| edge.provisional).count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.cycle_confirmed)
            .count(),
        result.edges.iter().filter(|edge| edge.expanded).count(),
        components.len(),
        components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        components.first().map_or(0, Vec::len),
        components
            .iter()
            .map(Vec::len)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(","),
        options.sample_mode,
        options.max_features,
        options.jobs,
        result.runtime_seconds,
    );
    if let Some(reproduce_command) = &options.reproduce_command {
        report.push_str(&format!("\nreproduce_command:\n{}\n", reproduce_command));
    }
    report.push_str(&format!(
        "\ncontact_blob_extraction:\nmin_area_px: {}\nmax_blobs_per_mask: {}\n",
        crate::common::CONTACT_BLOB_MIN_AREA,
        crate::common::CONTACT_BLOB_MAX_PER_MASK,
    ));
    report.push_str(&format!(
        "\nevidence_mode: {}\ngraph_signature: {:016x}\nrequested_patches: {}\nsample_step_x: {}\nsample_step_y: {}\nforeground_mask: {}\nridge_foreground: {}\nforeground_erosion_radius: {}\nforeground_low_stddev: {:.2}\nforeground_high_stddev: {:.2}\nmin_foreground_support: {:.3}\nmean_foreground_coverage: {:.4}\n",
        if options.image_assisted { "image-assisted-legacy" } else { "descriptor-only" },
        result.graph_signature,
        options
            .patches
            .map(|value| value.to_string())
            .unwrap_or_else(|| "auto".to_owned()),
        options.sample_step_x(),
        options.sample_step_y(),
        yes_no(!options.no_foreground_mask),
        yes_no(!options.no_ridge_foreground),
        options.foreground_erosion_radius,
        options.foreground_low_stddev,
        options.foreground_high_stddev,
        options.min_foreground_support,
        result
            .patches
            .iter()
            .map(|patch| patch.foreground_coverage)
            .sum::<f64>()
            / result.patches.len().max(1) as f64,
    ));
    if !options.image_assisted {
        report.push_str(
            "stitching_evidence: descriptors-and-feature-geometry-only\nsource_image_use: simulation-generation-and-ground-truth-evaluation-only\n",
        );
        report.push_str(&format!(
            "max_orientation_rms_degrees: {:.2}\nmax_pair_distance_rms: {:.2}\ncorroboration_max_orientation_rms_degrees: {:.2}\ncorroboration_max_pair_distance_rms: {:.2}\n",
            options.max_orientation_rms_degrees,
            options.max_pair_distance_rms,
            options.corroboration_max_orientation_rms_degrees,
            options.corroboration_max_pair_distance_rms,
        ));
    }
    report.push_str(&format!(
        "\nedge_audit_metrics:\ntruth_overlap_threshold: {:.4}\naccepted_edge_fuzzy_overlap_threshold: {:.4}\noverlapping_pairs: {}\ncorrect_accepted_edges: {}\nbad_accepted_edges: {}\ntopology_promoted_edges: {}\ncorrect_topology_promoted_edges: {}\nbad_topology_promoted_edges: {}\ntopology_promotion_precision: {:.4}\ntopology_promotion_recall_gain: {:.4}\nedge_precision: {:.4}\nedge_recall: {:.4}\nground_truth_largest_component: {}\ncorrect_largest_component: {}\nrecoverable_component_recall: {:.4}\n",
        AUDIT_MIN_TRUTH_OVERLAP,
        AUDIT_FUZZY_TRUTH_OVERLAP,
        result.edge_audit.overlapping_pairs,
        result.edge_audit.correct_accepted_edges,
        result.edge_audit.bad_accepted_edges,
        result.edge_audit.topology_promoted_edges,
        result.edge_audit.correct_topology_promoted_edges,
        result.edge_audit.bad_topology_promoted_edges,
        result.edge_audit.topology_promotion_precision,
        result.edge_audit.topology_promotion_recall_gain,
        result.edge_audit.edge_precision,
        result.edge_audit.edge_recall,
        result.edge_audit.ground_truth_largest_component,
        result.edge_audit.correct_largest_component,
        result.edge_audit.recoverable_component_recall,
    ));
    report.push_str(&format!(
        "\ncoverage_metrics:\nsource_capture_coverage: {:.4}\nsource_placed_coverage: {:.4}\nrecoverable_coverage: {:.4}\nreconstruction_iou: {:.4}\nplacement_precision: {:.4}\nlargest_component_foreground_ratio: {:.4}\nqualified_foreground_threshold: 0.1000\nqualified_patches: {}\nplaced_qualified_patches: {}\nqualified_patch_recall: {:.4}\n",
        result.coverage.source_capture_coverage,
        result.coverage.source_placed_coverage,
        result.coverage.recoverable_coverage,
        result.coverage.reconstruction_iou,
        result.coverage.placement_precision,
        result.coverage.largest_component_foreground_ratio,
        result.coverage.qualified_patches,
        result.coverage.placed_qualified_patches,
        safe_ratio(
            result.coverage.placed_qualified_patches as f64,
            result.coverage.qualified_patches as f64,
        ),
    ));
    if descriptor_visuals {
        report.push_str(
            "\ndescriptor_gallery_outputs:\n- descriptors/index.md\n- descriptors/flow.md\n- descriptors/<patch>/*.png\n- descriptors/flow/*.png\n",
        );
        if options.depth_band_visuals {
            report.push_str("- descriptors/<patch>/contact-peak-98th.png\n- descriptors/<patch>/contact-low-98th.png\n");
        }
    }
    report.push_str(&program_arguments_report());
    fs::write(output.join("mosaic-report.txt"), report)?;
    Ok(())
}
