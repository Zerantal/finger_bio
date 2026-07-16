use super::*;

pub(in crate::mosaic) fn write_benchmark_outputs(
    output: &Path,
    suite: MosaicBenchmarkSuite,
    identities: &[String],
    seeds: &[u64],
    cases: &[BenchmarkCase],
    rows: &[(BenchmarkCase, SummaryRow)],
    promotion_diagnostics: &[TopologyPromotionDiagnostic],
    gates: &[BenchmarkGateResult],
    run_artifacts: bool,
    benchmark_jobs: usize,
) -> AppResult<()> {
    write_benchmark_summary_csv(output, rows)?;
    write_benchmark_topology_promotions_csv(output, promotion_diagnostics)?;
    write_benchmark_gates_csv(output, gates)?;
    let correct_total = rows
        .iter()
        .map(|(_, row)| row.correct_accepted_edges)
        .sum::<usize>();
    let bad_total = rows
        .iter()
        .map(|(_, row)| row.bad_accepted_edges)
        .sum::<usize>();
    let topology_promoted_total = rows
        .iter()
        .map(|(_, row)| row.topology_promoted_edges)
        .sum::<usize>();
    let correct_topology_promoted_total = rows
        .iter()
        .map(|(_, row)| row.correct_topology_promoted_edges)
        .sum::<usize>();
    let bad_topology_promoted_total = rows
        .iter()
        .map(|(_, row)| row.bad_topology_promoted_edges)
        .sum::<usize>();
    let contact_blob_promoted_total = rows
        .iter()
        .map(|(_, row)| row.contact_blob_promoted_edges)
        .sum::<usize>();
    let correct_contact_blob_promoted_total = rows
        .iter()
        .map(|(_, row)| row.correct_contact_blob_promoted_edges)
        .sum::<usize>();
    let bad_contact_blob_promoted_total = rows
        .iter()
        .map(|(_, row)| row.bad_contact_blob_promoted_edges)
        .sum::<usize>();
    let overlapping_total = rows
        .iter()
        .map(|(_, row)| row.overlapping_pairs)
        .sum::<usize>();
    let failed_gates = gates.iter().filter(|gate| !gate.passed).count();
    let report = format!(
        "FT9201 deterministic mosaic benchmark\n======================================\n\nsuite: {}\nruns: {}\ncases: {}\nidentities: {}\nseeds: {}\nbenchmark_jobs: {}\nrun_artifacts: {}\ncorrect_accepted_edges_total: {}\nbad_accepted_edges_total: {}\ntopology_promoted_edges_total: {}\ncorrect_topology_promoted_edges_total: {}\nbad_topology_promoted_edges_total: {}\ncontact_blob_promoted_edges_total: {}\ncorrect_contact_blob_promoted_edges_total: {}\nbad_contact_blob_promoted_edges_total: {}\ntopology_promotion_precision_aggregate: {:.4}\ntopology_promotion_recall_gain_aggregate: {:.4}\noverlapping_pairs_total: {}\nedge_precision_aggregate: {:.4}\nedge_recall_aggregate: {:.4}\nrecoverable_component_recall_mean: {:.4}\nreconstruction_iou_mean: {:.4}\nqualified_patch_recall_mean: {:.4}\nfailed_gates: {}\n{}\ncase_definitions:\n{}\noutputs:\n- mosaic-benchmark-summary.csv\n- mosaic-benchmark-topology-promotions.csv\n- mosaic-benchmark-gates.csv\n- mosaic-benchmark-report.txt\n{}\n",
        benchmark_suite_name(suite),
        rows.len(),
        cases.len(),
        identities.join(","),
        seeds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        benchmark_jobs,
        yes_no(run_artifacts),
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
        overlapping_total,
        safe_ratio(correct_total as f64, (correct_total + bad_total) as f64),
        safe_ratio(correct_total as f64, overlapping_total as f64),
        rows.iter()
            .map(|(_, row)| row.recoverable_component_recall)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|(_, row)| row.coverage.reconstruction_iou)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|(_, row)| {
                safe_ratio(
                    row.coverage.placed_qualified_patches as f64,
                    row.coverage.qualified_patches as f64,
                )
            })
            .sum::<f64>()
            / rows.len().max(1) as f64,
        failed_gates,
        program_arguments_report(),
        benchmark_case_report(cases),
        if run_artifacts {
            "- <case>__<identity>__seed-<seed>/mosaic-report.txt\n- <case>__<identity>__seed-<seed>/pairwise-matches.csv\n- <case>__<identity>__seed-<seed>/topology-promotions.csv"
        } else {
            ""
        },
    );
    fs::write(output.join("mosaic-benchmark-report.txt"), report)?;
    Ok(())
}

fn write_benchmark_summary_csv(
    output: &Path,
    rows: &[(BenchmarkCase, SummaryRow)],
) -> AppResult<()> {
    let mut writer = ::csv::Writer::from_path(output.join("mosaic-benchmark-summary.csv"))?;
    writer.write_record([
        "case",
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
    for (case, row) in rows {
        writer.write_record([
            case.name.clone(),
            row.run_id.clone(),
            row.identity.clone(),
            row.seed.to_string(),
            row.output_dir.display().to_string(),
            if case.options.image_assisted {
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
    Ok(())
}

fn write_benchmark_topology_promotions_csv(
    output: &Path,
    rows: &[TopologyPromotionDiagnostic],
) -> AppResult<()> {
    let mut writer =
        ::csv::Writer::from_path(output.join("mosaic-benchmark-topology-promotions.csv"))?;
    writer.write_record([
        "case",
        "run_id",
        "identity",
        "seed",
        "a",
        "b",
        "correct",
        "truth_overlap_ratio",
        "gt_angle_error_deg",
        "gt_translation_error",
        "inliers",
        "avg_hamming",
        "avg_spectral",
        "residual_rms",
        "inlier_spread",
        "orientation_rms_deg",
        "pair_distance_rms",
        "estimated_overlap_ratio",
        "neighbor_consistency",
        "neighbor_hits",
        "neighbor_total",
        "geometry_score",
        "score",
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
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
    ])?;
    for row in rows {
        writer.write_record([
            row.case_name.clone(),
            row.run_id.clone(),
            row.identity.clone(),
            row.seed.to_string(),
            row.a.clone(),
            row.b.clone(),
            yes_no(row.correct).to_owned(),
            format!("{:.4}", row.truth_overlap_ratio),
            format!("{:.2}", row.gt_angle_error_degrees),
            format!("{:.2}", row.gt_translation_error),
            row.inliers.to_string(),
            format!("{:.2}", row.average_hamming),
            format!("{:.4}", row.average_spectral),
            format!("{:.2}", row.residual_rms),
            format!("{:.2}", row.inlier_spread),
            format!("{:.2}", row.orientation_rms_degrees),
            format!("{:.2}", row.pair_distance_rms),
            format!("{:.4}", row.estimated_overlap_ratio),
            format!("{:.4}", row.neighbor_consistency),
            row.neighbor_hits.to_string(),
            row.neighbor_total.to_string(),
            format!("{:.2}", row.geometry_score),
            format!("{:.2}", row.score),
            format!("{:.2}", row.angle_degrees),
            format!("{:.2}", row.tx),
            format!("{:.2}", row.ty),
            row.topology_support.to_string(),
            row.topology_weighted_support.to_string(),
            format!("{:.4}", row.topology_combined_weighted_support),
            row.ending_support.to_string(),
            row.bifurcation_support.to_string(),
            row.gap_support.to_string(),
            row.ordinary_endpoint_support.to_string(),
            row.anchor_descriptor_matches.to_string(),
            format!("{:.4}", row.anchor_descriptor_weighted_support),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn write_benchmark_gates_csv(output: &Path, gates: &[BenchmarkGateResult]) -> AppResult<()> {
    let mut writer = ::csv::Writer::from_path(output.join("mosaic-benchmark-gates.csv"))?;
    writer.write_record(["gate", "value", "threshold", "passed"])?;
    for gate in gates {
        writer.write_record([
            gate.name,
            &format!("{:.4}", gate.value),
            &format!("{:.4}", gate.threshold),
            yes_no(gate.passed),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn benchmark_case_report(cases: &[BenchmarkCase]) -> String {
    cases
        .iter()
        .map(|case| {
            format!(
                "- {}: sample_mode={} descriptor_mode={} topology_source={} topology_thinning={} topology_thinning_scale={} patches={} patch_order_seed={}\n",
                case.name,
                sample_mode_name(case.options.sample_mode),
                descriptor_choice_name(case.options.descriptor_mode),
                if case.options.use_legacy_topology {
                    "legacy"
                } else {
                    "ridgemap"
                },
                topology_thinning_choice_name(case.options.topology_thinning),
                crate::common::DEFAULT_TOPOLOGY_THINNING_SCALE,
                case.options
                    .patches
                    .map_or_else(String::new, |value| value.to_string()),
                case.options
                    .patch_order_seed
                    .map_or_else(String::new, |value| value.to_string()),
            )
        })
        .collect()
}

fn benchmark_suite_name(value: MosaicBenchmarkSuite) -> &'static str {
    match value {
        MosaicBenchmarkSuite::Configured => "configured",
        MosaicBenchmarkSuite::Core => "core",
        MosaicBenchmarkSuite::DescriptorModes => "descriptor-modes",
    }
}
