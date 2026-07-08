use super::*;

pub(in crate::mosaic) struct SummaryRow {
    pub(in crate::mosaic) run_id: String,
    pub(in crate::mosaic) identity: String,
    pub(in crate::mosaic) seed: u64,
    pub(in crate::mosaic) output_dir: PathBuf,
    pub(in crate::mosaic) patches: usize,
    pub(in crate::mosaic) pairwise_edges: usize,
    pub(in crate::mosaic) accepted_edges: usize,
    pub(in crate::mosaic) expanded_edges: usize,
    pub(in crate::mosaic) provisional_edges: usize,
    pub(in crate::mosaic) correct_accepted_edges: usize,
    pub(in crate::mosaic) bad_accepted_edges: usize,
    pub(in crate::mosaic) topology_promoted_edges: usize,
    pub(in crate::mosaic) correct_topology_promoted_edges: usize,
    pub(in crate::mosaic) bad_topology_promoted_edges: usize,
    pub(in crate::mosaic) contact_blob_promoted_edges: usize,
    pub(in crate::mosaic) correct_contact_blob_promoted_edges: usize,
    pub(in crate::mosaic) bad_contact_blob_promoted_edges: usize,
    pub(in crate::mosaic) topology_promotion_precision: f64,
    pub(in crate::mosaic) topology_promotion_recall_gain: f64,
    pub(in crate::mosaic) overlapping_pairs: usize,
    pub(in crate::mosaic) edge_precision: f64,
    pub(in crate::mosaic) edge_recall: f64,
    pub(in crate::mosaic) ground_truth_largest_component: usize,
    pub(in crate::mosaic) correct_largest_component: usize,
    pub(in crate::mosaic) recoverable_component_recall: f64,
    pub(in crate::mosaic) graph_signature: u64,
    pub(in crate::mosaic) estimated_patches: usize,
    pub(in crate::mosaic) linked_estimated_patches: usize,
    pub(in crate::mosaic) components: usize,
    pub(in crate::mosaic) nontrivial_components: usize,
    pub(in crate::mosaic) largest_component: usize,
    pub(in crate::mosaic) mean_angle_error: Option<f64>,
    pub(in crate::mosaic) max_angle_error: Option<f64>,
    pub(in crate::mosaic) mean_translation_error: Option<f64>,
    pub(in crate::mosaic) max_translation_error: Option<f64>,
    pub(in crate::mosaic) coverage: CoverageMetrics,
    pub(in crate::mosaic) runtime_seconds: f64,
}

pub(in crate::mosaic) fn summary_row(
    run_id: &str,
    identity: &str,
    seed: u64,
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> SummaryRow {
    let components = connected_components(result.patches.len(), &result.edges);
    let (_, component_ids) = component_map(result.patches.len(), &result.edges);
    let contact_blob_counts = contact_blob_promotion_counts(result, options);
    let linked: Vec<_> = result
        .poses
        .iter()
        .enumerate()
        .filter_map(|(index, pose)| {
            pose.filter(|_| components[component_ids[index] - 1].len() > 1)
                .map(|pose| (index, pose))
        })
        .collect();
    let angle_errors: Vec<_> = linked
        .iter()
        .map(|(index, pose)| transform_angle_error_degrees(*pose, result.ground_truth[*index]))
        .collect();
    let translation_errors: Vec<_> = linked
        .iter()
        .map(|(index, pose)| transform_translation_error(*pose, result.ground_truth[*index]))
        .collect();
    SummaryRow {
        run_id: run_id.to_owned(),
        identity: identity.to_owned(),
        seed,
        output_dir: output.to_path_buf(),
        patches: result.patches.len(),
        pairwise_edges: result.edges.len(),
        accepted_edges: result.edges.iter().filter(|edge| edge.accepted).count(),
        expanded_edges: result.edges.iter().filter(|edge| edge.expanded).count(),
        provisional_edges: result.edges.iter().filter(|edge| edge.provisional).count(),
        correct_accepted_edges: result.edge_audit.correct_accepted_edges,
        bad_accepted_edges: result.edge_audit.bad_accepted_edges,
        topology_promoted_edges: result.edge_audit.topology_promoted_edges,
        correct_topology_promoted_edges: result.edge_audit.correct_topology_promoted_edges,
        bad_topology_promoted_edges: result.edge_audit.bad_topology_promoted_edges,
        contact_blob_promoted_edges: contact_blob_counts.promoted,
        correct_contact_blob_promoted_edges: contact_blob_counts.correct,
        bad_contact_blob_promoted_edges: contact_blob_counts.bad,
        topology_promotion_precision: result.edge_audit.topology_promotion_precision,
        topology_promotion_recall_gain: result.edge_audit.topology_promotion_recall_gain,
        overlapping_pairs: result.edge_audit.overlapping_pairs,
        edge_precision: result.edge_audit.edge_precision,
        edge_recall: result.edge_audit.edge_recall,
        ground_truth_largest_component: result.edge_audit.ground_truth_largest_component,
        correct_largest_component: result.edge_audit.correct_largest_component,
        recoverable_component_recall: result.edge_audit.recoverable_component_recall,
        graph_signature: result.graph_signature,
        estimated_patches: result.poses.iter().flatten().count(),
        linked_estimated_patches: linked.len(),
        components: components.len(),
        nontrivial_components: components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        largest_component: components.first().map_or(0, Vec::len),
        mean_angle_error: mean(&angle_errors),
        max_angle_error: maximum(&angle_errors),
        mean_translation_error: mean(&translation_errors),
        max_translation_error: maximum(&translation_errors),
        coverage: result.coverage,
        runtime_seconds: result.runtime_seconds,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ContactBlobPromotionCounts {
    promoted: usize,
    correct: usize,
    bad: usize,
}

fn contact_blob_promotion_counts(
    result: &SimulationResult,
    options: &MosaicOptions,
) -> ContactBlobPromotionCounts {
    let mut counts = ContactBlobPromotionCounts::default();
    for (edge, audit) in result
        .edges
        .iter()
        .zip(&result.contact_blob_promotion_audit)
    {
        if !audit.promoted {
            continue;
        }
        counts.promoted += 1;
        let truth = result.ground_truth[edge.b]
            .inverse()
            .compose(result.ground_truth[edge.a]);
        let truth_overlap = patch_overlap_ratio(
            result.patches[edge.a].raw.image.width(),
            result.patches[edge.a].raw.image.height(),
            truth,
            2,
        );
        let correct = truth_overlap >= AUDIT_FUZZY_TRUTH_OVERLAP
            && transform_angle_error_degrees(edge.transform_ab, truth) <= options.audit_max_angle
            && transform_translation_error(edge.transform_ab, truth)
                <= options.audit_max_translation;
        if correct {
            counts.correct += 1;
        } else {
            counts.bad += 1;
        }
    }
    counts
}

pub(in crate::mosaic) fn write_batch_outputs(
    output: &Path,
    identities: &[String],
    seeds: &[u64],
    rows: &[SummaryRow],
    options: &MosaicOptions,
) -> AppResult<()> {
    let mut writer = ::csv::Writer::from_path(output.join("mosaic-batch-summary.csv"))?;
    writer.write_record([
        "run_id",
        "identity",
        "seed",
        "output_dir",
        "evidence_mode",
        "graph_signature",
        "patches",
        "pairwise_edges",
        "accepted_edges",
        "expanded_edges",
        "provisional_edges",
        "correct_accepted_edges",
        "bad_accepted_edges",
        "topology_promoted_edges",
        "correct_topology_promoted_edges",
        "bad_topology_promoted_edges",
        "contact_blob_promoted_edges",
        "correct_contact_blob_promoted_edges",
        "bad_contact_blob_promoted_edges",
        "topology_promotion_precision",
        "topology_promotion_recall_gain",
        "overlapping_pairs",
        "edge_precision",
        "edge_recall",
        "ground_truth_largest_component",
        "correct_largest_component",
        "recoverable_component_recall",
        "estimated_patches",
        "linked_estimated_patches",
        "components",
        "nontrivial_components",
        "largest_component",
        "mean_angle_error_deg",
        "max_angle_error_deg",
        "mean_translation_error",
        "max_translation_error",
        "runtime_s",
        "jobs",
        "edge_min_corr",
        "edge_base_min_corr",
        "edge_min_inliers",
        "edge_base_min_inliers",
        "edge_max_hamming",
        "edge_min_spread",
        "source_capture_coverage",
        "source_placed_coverage",
        "recoverable_coverage",
        "reconstruction_iou",
        "placement_precision",
        "largest_component_foreground_ratio",
        "qualified_patches",
        "placed_qualified_patches",
        "qualified_patch_recall",
    ])?;
    for row in rows {
        writer.write_record([
            row.run_id.clone(),
            row.identity.clone(),
            row.seed.to_string(),
            row.output_dir.display().to_string(),
            if options.image_assisted {
                "image-assisted-legacy".to_owned()
            } else {
                "descriptor-only".to_owned()
            },
            format!("{:016x}", row.graph_signature),
            row.patches.to_string(),
            row.pairwise_edges.to_string(),
            row.accepted_edges.to_string(),
            row.expanded_edges.to_string(),
            row.provisional_edges.to_string(),
            row.correct_accepted_edges.to_string(),
            row.bad_accepted_edges.to_string(),
            row.topology_promoted_edges.to_string(),
            row.correct_topology_promoted_edges.to_string(),
            row.bad_topology_promoted_edges.to_string(),
            row.contact_blob_promoted_edges.to_string(),
            row.correct_contact_blob_promoted_edges.to_string(),
            row.bad_contact_blob_promoted_edges.to_string(),
            format!("{:.4}", row.topology_promotion_precision),
            format!("{:.4}", row.topology_promotion_recall_gain),
            row.overlapping_pairs.to_string(),
            format!("{:.4}", row.edge_precision),
            format!("{:.4}", row.edge_recall),
            row.ground_truth_largest_component.to_string(),
            row.correct_largest_component.to_string(),
            format!("{:.4}", row.recoverable_component_recall),
            row.estimated_patches.to_string(),
            row.linked_estimated_patches.to_string(),
            row.components.to_string(),
            row.nontrivial_components.to_string(),
            row.largest_component.to_string(),
            optional_decimal(row.mean_angle_error),
            optional_decimal(row.max_angle_error),
            optional_decimal(row.mean_translation_error),
            optional_decimal(row.max_translation_error),
            format!("{:.2}", row.runtime_seconds),
            options.jobs.to_string(),
            format!("{:.3}", options.edge_min_corr),
            format!("{:.3}", options.edge_base_min_corr),
            options.edge_min_inliers.to_string(),
            options.edge_base_min_inliers.to_string(),
            format!("{:.2}", options.edge_max_hamming),
            format!("{:.2}", options.edge_min_spread),
            format!("{:.4}", row.coverage.source_capture_coverage),
            format!("{:.4}", row.coverage.source_placed_coverage),
            format!("{:.4}", row.coverage.recoverable_coverage),
            format!("{:.4}", row.coverage.reconstruction_iou),
            format!("{:.4}", row.coverage.placement_precision),
            format!("{:.4}", row.coverage.largest_component_foreground_ratio),
            row.coverage.qualified_patches.to_string(),
            row.coverage.placed_qualified_patches.to_string(),
            format!(
                "{:.4}",
                safe_ratio(
                    row.coverage.placed_qualified_patches as f64,
                    row.coverage.qualified_patches as f64,
                )
            ),
        ])?;
    }
    writer.flush()?;
    let estimated: Vec<_> = rows.iter().map(|row| row.estimated_patches).collect();
    let largest: Vec<_> = rows.iter().map(|row| row.largest_component).collect();
    let correct_total = rows
        .iter()
        .map(|row| row.correct_accepted_edges)
        .sum::<usize>();
    let bad_total = rows.iter().map(|row| row.bad_accepted_edges).sum::<usize>();
    let topology_promoted_total = rows
        .iter()
        .map(|row| row.topology_promoted_edges)
        .sum::<usize>();
    let correct_topology_promoted_total = rows
        .iter()
        .map(|row| row.correct_topology_promoted_edges)
        .sum::<usize>();
    let bad_topology_promoted_total = rows
        .iter()
        .map(|row| row.bad_topology_promoted_edges)
        .sum::<usize>();
    let contact_blob_promoted_total = rows
        .iter()
        .map(|row| row.contact_blob_promoted_edges)
        .sum::<usize>();
    let correct_contact_blob_promoted_total = rows
        .iter()
        .map(|row| row.correct_contact_blob_promoted_edges)
        .sum::<usize>();
    let bad_contact_blob_promoted_total = rows
        .iter()
        .map(|row| row.bad_contact_blob_promoted_edges)
        .sum::<usize>();
    let overlapping_total = rows.iter().map(|row| row.overlapping_pairs).sum::<usize>();
    let report = format!(
        "FT9201 mosaic batch validation\n==============================\n\nevidence_mode: {}\nruns: {}\nidentities: {}\nseeds: {}\njobs: {}\noverlapping_pairs_total: {}\ncorrect_accepted_edges_total: {}\nbad_accepted_edges_total: {}\ntopology_promoted_edges_total: {}\ncorrect_topology_promoted_edges_total: {}\nbad_topology_promoted_edges_total: {}\ncontact_blob_promoted_edges_total: {}\ncorrect_contact_blob_promoted_edges_total: {}\nbad_contact_blob_promoted_edges_total: {}\ntopology_promotion_precision_aggregate: {:.4}\ntopology_promotion_recall_gain_aggregate: {:.4}\nedge_precision_aggregate: {:.4}\nedge_recall_aggregate: {:.4}\nedge_precision_macro_mean: {:.4}\nedge_recall_macro_mean: {:.4}\nrecoverable_component_recall_mean: {:.4}\nestimated_patches_min/median/max: {}\nlargest_component_min/median/max: {}\nsource_capture_coverage_mean: {:.4}\nsource_placed_coverage_mean: {:.4}\nrecoverable_coverage_mean: {:.4}\nreconstruction_iou_mean: {:.4}\nruntime_s_mean: {:.2}\n{}\noutputs:\n- mosaic-batch-summary.csv\n- <identity>__seed-<seed>/mosaic-report.txt\n- <identity>__seed-<seed>/pairwise-matches.csv\n",
        if options.image_assisted {
            "image-assisted-legacy"
        } else {
            "descriptor-only"
        },
        rows.len(),
        identities.len(),
        seeds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        options.jobs,
        overlapping_total,
        correct_total,
        bad_total,
        topology_promoted_total,
        correct_topology_promoted_total,
        bad_topology_promoted_total,
        contact_blob_promoted_total,
        correct_contact_blob_promoted_total,
        bad_contact_blob_promoted_total,
        safe_ratio(
            correct_topology_promoted_total as f64,
            (correct_topology_promoted_total + bad_topology_promoted_total) as f64,
        ),
        safe_ratio(
            correct_topology_promoted_total as f64,
            overlapping_total as f64
        ),
        safe_ratio(correct_total as f64, (correct_total + bad_total) as f64),
        safe_ratio(correct_total as f64, overlapping_total as f64),
        rows.iter().map(|row| row.edge_precision).sum::<f64>() / rows.len().max(1) as f64,
        rows.iter().map(|row| row.edge_recall).sum::<f64>() / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.recoverable_component_recall)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        min_median_max(&estimated),
        min_median_max(&largest),
        rows.iter()
            .map(|row| row.coverage.source_capture_coverage)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.coverage.source_placed_coverage)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.coverage.recoverable_coverage)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.coverage.reconstruction_iou)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter().map(|row| row.runtime_seconds).sum::<f64>() / rows.len().max(1) as f64,
        program_arguments_report(),
    );
    fs::write(output.join("mosaic-batch-report.txt"), report)?;
    Ok(())
}
