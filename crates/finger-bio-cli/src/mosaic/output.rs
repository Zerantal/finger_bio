use super::*;

use crate::common::{csv_escape, program_arguments_report, yes_no};

mod csv;
mod run;

pub(super) use csv::*;
pub(super) use run::*;

pub(super) struct SummaryRow {
    pub(super) run_id: String,
    pub(super) identity: String,
    pub(super) seed: u64,
    pub(super) output_dir: PathBuf,
    pub(super) patches: usize,
    pub(super) pairwise_edges: usize,
    pub(super) accepted_edges: usize,
    pub(super) expanded_edges: usize,
    pub(super) provisional_edges: usize,
    pub(super) correct_accepted_edges: usize,
    pub(super) bad_accepted_edges: usize,
    pub(super) topology_promoted_edges: usize,
    pub(super) correct_topology_promoted_edges: usize,
    pub(super) bad_topology_promoted_edges: usize,
    pub(super) topology_promotion_precision: f64,
    pub(super) topology_promotion_recall_gain: f64,
    pub(super) overlapping_pairs: usize,
    pub(super) edge_precision: f64,
    pub(super) edge_recall: f64,
    pub(super) ground_truth_largest_component: usize,
    pub(super) correct_largest_component: usize,
    pub(super) recoverable_component_recall: f64,
    pub(super) graph_signature: u64,
    pub(super) estimated_patches: usize,
    pub(super) linked_estimated_patches: usize,
    pub(super) components: usize,
    pub(super) nontrivial_components: usize,
    pub(super) largest_component: usize,
    pub(super) mean_angle_error: Option<f64>,
    pub(super) max_angle_error: Option<f64>,
    pub(super) mean_translation_error: Option<f64>,
    pub(super) max_translation_error: Option<f64>,
    pub(super) coverage: CoverageMetrics,
    pub(super) runtime_seconds: f64,
}

pub(super) fn summary_row(
    run_id: &str,
    identity: &str,
    seed: u64,
    output: &Path,
    result: &SimulationResult,
    _options: &MosaicOptions,
) -> SummaryRow {
    let components = connected_components(result.patches.len(), &result.edges);
    let (_, component_ids) = component_map(result.patches.len(), &result.edges);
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

pub(super) fn write_batch_outputs(
    output: &Path,
    identities: &[String],
    seeds: &[u64],
    rows: &[SummaryRow],
    options: &MosaicOptions,
) -> AppResult<()> {
    let mut csv = String::from(
        "run_id,identity,seed,output_dir,evidence_mode,graph_signature,patches,pairwise_edges,accepted_edges,expanded_edges,provisional_edges,correct_accepted_edges,bad_accepted_edges,topology_promoted_edges,correct_topology_promoted_edges,bad_topology_promoted_edges,topology_promotion_precision,topology_promotion_recall_gain,overlapping_pairs,edge_precision,edge_recall,ground_truth_largest_component,correct_largest_component,recoverable_component_recall,estimated_patches,linked_estimated_patches,components,nontrivial_components,largest_component,mean_angle_error_deg,max_angle_error_deg,mean_translation_error,max_translation_error,runtime_s,jobs,edge_min_corr,edge_base_min_corr,edge_min_inliers,edge_base_min_inliers,edge_max_hamming,edge_min_spread,source_capture_coverage,source_placed_coverage,recoverable_coverage,reconstruction_iou,placement_precision,largest_component_foreground_ratio,qualified_patches,placed_qualified_patches,qualified_patch_recall\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{:016x},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{},{:.4},{:.4},{},{},{:.4},{},{},{},{},{},{},{},{},{},{:.2},{},{:.3},{:.3},{},{},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.4}\n",
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            csv_escape(&row.output_dir.display().to_string()),
            if options.image_assisted { "image-assisted-legacy" } else { "descriptor-only" },
            row.graph_signature,
            row.patches,
            row.pairwise_edges,
            row.accepted_edges,
            row.expanded_edges,
            row.provisional_edges,
            row.correct_accepted_edges,
            row.bad_accepted_edges,
            row.topology_promoted_edges,
            row.correct_topology_promoted_edges,
            row.bad_topology_promoted_edges,
            row.topology_promotion_precision,
            row.topology_promotion_recall_gain,
            row.overlapping_pairs,
            row.edge_precision,
            row.edge_recall,
            row.ground_truth_largest_component,
            row.correct_largest_component,
            row.recoverable_component_recall,
            row.estimated_patches,
            row.linked_estimated_patches,
            row.components,
            row.nontrivial_components,
            row.largest_component,
            optional_decimal(row.mean_angle_error),
            optional_decimal(row.max_angle_error),
            optional_decimal(row.mean_translation_error),
            optional_decimal(row.max_translation_error),
            row.runtime_seconds,
            options.jobs,
            options.edge_min_corr,
            options.edge_base_min_corr,
            options.edge_min_inliers,
            options.edge_base_min_inliers,
            options.edge_max_hamming,
            options.edge_min_spread,
            row.coverage.source_capture_coverage,
            row.coverage.source_placed_coverage,
            row.coverage.recoverable_coverage,
            row.coverage.reconstruction_iou,
            row.coverage.placement_precision,
            row.coverage.largest_component_foreground_ratio,
            row.coverage.qualified_patches,
            row.coverage.placed_qualified_patches,
            safe_ratio(
                row.coverage.placed_qualified_patches as f64,
                row.coverage.qualified_patches as f64,
            ),
        ));
    }
    fs::write(output.join("mosaic-batch-summary.csv"), csv)?;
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
    let overlapping_total = rows.iter().map(|row| row.overlapping_pairs).sum::<usize>();
    let report = format!(
        "FT9201 mosaic batch validation\n==============================\n\nevidence_mode: {}\nruns: {}\nidentities: {}\nseeds: {}\njobs: {}\noverlapping_pairs_total: {}\ncorrect_accepted_edges_total: {}\nbad_accepted_edges_total: {}\ntopology_promoted_edges_total: {}\ncorrect_topology_promoted_edges_total: {}\nbad_topology_promoted_edges_total: {}\ntopology_promotion_precision_aggregate: {:.4}\ntopology_promotion_recall_gain_aggregate: {:.4}\nedge_precision_aggregate: {:.4}\nedge_recall_aggregate: {:.4}\nedge_precision_macro_mean: {:.4}\nedge_recall_macro_mean: {:.4}\nrecoverable_component_recall_mean: {:.4}\nestimated_patches_min/median/max: {}\nlargest_component_min/median/max: {}\nsource_capture_coverage_mean: {:.4}\nsource_placed_coverage_mean: {:.4}\nrecoverable_coverage_mean: {:.4}\nreconstruction_iou_mean: {:.4}\nruntime_s_mean: {:.2}\n{}\noutputs:\n- mosaic-batch-summary.csv\n- <identity>__seed-<seed>/mosaic-report.txt\n- <identity>__seed-<seed>/pairwise-matches.csv\n",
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

pub(super) fn write_benchmark_outputs(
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
    let overlapping_total = rows
        .iter()
        .map(|(_, row)| row.overlapping_pairs)
        .sum::<usize>();
    let failed_gates = gates.iter().filter(|gate| !gate.passed).count();
    let report = format!(
        "FT9201 deterministic mosaic benchmark\n======================================\n\nsuite: {}\nruns: {}\ncases: {}\nidentities: {}\nseeds: {}\nbenchmark_jobs: {}\nrun_artifacts: {}\ncorrect_accepted_edges_total: {}\nbad_accepted_edges_total: {}\ntopology_promoted_edges_total: {}\ncorrect_topology_promoted_edges_total: {}\nbad_topology_promoted_edges_total: {}\ntopology_promotion_precision_aggregate: {:.4}\ntopology_promotion_recall_gain_aggregate: {:.4}\noverlapping_pairs_total: {}\nedge_precision_aggregate: {:.4}\nedge_recall_aggregate: {:.4}\nrecoverable_component_recall_mean: {:.4}\nreconstruction_iou_mean: {:.4}\nqualified_patch_recall_mean: {:.4}\nfailed_gates: {}\n{}\ncase_definitions:\n{}\noutputs:\n- mosaic-benchmark-summary.csv\n- mosaic-benchmark-topology-promotions.csv\n- mosaic-benchmark-gates.csv\n- mosaic-benchmark-report.txt\n{}\n",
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
    let mut csv = String::from(
        "case,run_id,identity,seed,output_dir,evidence_mode,graph_signature,patches,pairwise_edges,accepted_edges,expanded_edges,provisional_edges,correct_accepted_edges,bad_accepted_edges,topology_promoted_edges,correct_topology_promoted_edges,bad_topology_promoted_edges,topology_promotion_precision,topology_promotion_recall_gain,overlapping_pairs,edge_precision,edge_recall,ground_truth_largest_component,correct_largest_component,recoverable_component_recall,estimated_patches,linked_estimated_patches,components,nontrivial_components,largest_component,mean_angle_error_deg,max_angle_error_deg,mean_translation_error,max_translation_error,runtime_s,source_capture_coverage,source_placed_coverage,recoverable_coverage,reconstruction_iou,placement_precision,largest_component_foreground_ratio,qualified_patches,placed_qualified_patches,qualified_patch_recall\n",
    );
    for (case, row) in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:016x},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{},{:.4},{:.4},{},{},{:.4},{},{},{},{},{},{},{},{},{},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.4}\n",
            csv_escape(&case.name),
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            csv_escape(&row.output_dir.display().to_string()),
            if case.options.image_assisted { "image-assisted-legacy" } else { "descriptor-only" },
            row.graph_signature,
            row.patches,
            row.pairwise_edges,
            row.accepted_edges,
            row.expanded_edges,
            row.provisional_edges,
            row.correct_accepted_edges,
            row.bad_accepted_edges,
            row.topology_promoted_edges,
            row.correct_topology_promoted_edges,
            row.bad_topology_promoted_edges,
            row.topology_promotion_precision,
            row.topology_promotion_recall_gain,
            row.overlapping_pairs,
            row.edge_precision,
            row.edge_recall,
            row.ground_truth_largest_component,
            row.correct_largest_component,
            row.recoverable_component_recall,
            row.estimated_patches,
            row.linked_estimated_patches,
            row.components,
            row.nontrivial_components,
            row.largest_component,
            optional_decimal(row.mean_angle_error),
            optional_decimal(row.max_angle_error),
            optional_decimal(row.mean_translation_error),
            optional_decimal(row.max_translation_error),
            row.runtime_seconds,
            row.coverage.source_capture_coverage,
            row.coverage.source_placed_coverage,
            row.coverage.recoverable_coverage,
            row.coverage.reconstruction_iou,
            row.coverage.placement_precision,
            row.coverage.largest_component_foreground_ratio,
            row.coverage.qualified_patches,
            row.coverage.placed_qualified_patches,
            safe_ratio(
                row.coverage.placed_qualified_patches as f64,
                row.coverage.qualified_patches as f64,
            ),
        ));
    }
    fs::write(output.join("mosaic-benchmark-summary.csv"), csv)?;
    Ok(())
}

fn write_benchmark_topology_promotions_csv(
    output: &Path,
    rows: &[TopologyPromotionDiagnostic],
) -> AppResult<()> {
    let mut csv = String::from(
        "case,run_id,identity,seed,a,b,correct,truth_overlap_ratio,gt_angle_error_deg,gt_translation_error,inliers,avg_hamming,avg_spectral,residual_rms,inlier_spread,orientation_rms_deg,pair_distance_rms,estimated_overlap_ratio,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty,topology_support,topology_weighted_support,topology_combined_weighted_support,ending_support,bifurcation_support,gap_support,ordinary_endpoint_support,anchor_descriptor_matches,anchor_descriptor_weighted_support\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.4},{:.2},{:.2},{},{:.2},{:.4},{:.2},{:.2},{:.2},{:.2},{:.4},{:.4},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.4},{},{},{},{},{},{:.4}\n",
            csv_escape(&row.case_name),
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            row.a,
            row.b,
            yes_no(row.correct),
            row.truth_overlap_ratio,
            row.gt_angle_error_degrees,
            row.gt_translation_error,
            row.inliers,
            row.average_hamming,
            row.average_spectral,
            row.residual_rms,
            row.inlier_spread,
            row.orientation_rms_degrees,
            row.pair_distance_rms,
            row.estimated_overlap_ratio,
            row.neighbor_consistency,
            row.neighbor_hits,
            row.neighbor_total,
            row.geometry_score,
            row.score,
            row.angle_degrees,
            row.tx,
            row.ty,
            row.topology_support,
            row.topology_weighted_support,
            row.topology_combined_weighted_support,
            row.ending_support,
            row.bifurcation_support,
            row.gap_support,
            row.ordinary_endpoint_support,
            row.anchor_descriptor_matches,
            row.anchor_descriptor_weighted_support,
        ));
    }
    fs::write(output.join("mosaic-benchmark-topology-promotions.csv"), csv)?;
    Ok(())
}

fn write_benchmark_gates_csv(output: &Path, gates: &[BenchmarkGateResult]) -> AppResult<()> {
    let mut csv = String::from("gate,value,threshold,passed\n");
    for gate in gates {
        csv.push_str(&format!(
            "{},{:.4},{:.4},{}\n",
            gate.name,
            gate.value,
            gate.threshold,
            yes_no(gate.passed),
        ));
    }
    fs::write(output.join("mosaic-benchmark-gates.csv"), csv)?;
    Ok(())
}

fn benchmark_case_report(cases: &[BenchmarkCase]) -> String {
    cases
        .iter()
        .map(|case| {
            format!(
                "- {}: sample_mode={} descriptor_mode={} patches={} patch_order_seed={}\n",
                case.name,
                sample_mode_name(case.options.sample_mode),
                descriptor_choice_name(case.options.descriptor_mode),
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

pub(super) fn write_baseline_compare_outputs(
    output: &Path,
    arguments: &MosaicBaselineCompareArgs,
    rows: &[BenchmarkComparisonRow],
) -> AppResult<()> {
    write_baseline_compare_csv(output, rows)?;
    write_baseline_compare_report(output, arguments, rows)?;
    Ok(())
}

fn write_baseline_compare_csv(output: &Path, rows: &[BenchmarkComparisonRow]) -> AppResult<()> {
    let mut csv = String::from(
        "key,status,baseline_run_id,current_run_id,baseline_graph_signature,current_graph_signature,graph_signature_changed,baseline_bad_accepted_edges,current_bad_accepted_edges,bad_accepted_edge_delta,edge_precision_delta,edge_recall_delta,recoverable_component_recall_delta,reconstruction_iou_delta,qualified_patch_recall_delta,passed,failures\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_escape(&row.key),
            csv_escape(&row.status),
            csv_escape(&optional_record_text(&row.baseline, |record| &record.run_id)),
            csv_escape(&optional_record_text(&row.current, |record| &record.run_id)),
            csv_escape(&optional_record_text(&row.baseline, |record| {
                &record.graph_signature
            })),
            csv_escape(&optional_record_text(&row.current, |record| {
                &record.graph_signature
            })),
            yes_no(row.graph_signature_changed),
            row.baseline
                .as_ref()
                .map_or_else(String::new, |record| record.bad_accepted_edges.to_string()),
            row.current
                .as_ref()
                .map_or_else(String::new, |record| record.bad_accepted_edges.to_string()),
            optional_signed_integer(row.bad_accepted_edge_delta),
            optional_delta(row.edge_precision_delta),
            optional_delta(row.edge_recall_delta),
            optional_delta(row.recoverable_component_recall_delta),
            optional_delta(row.reconstruction_iou_delta),
            optional_delta(row.qualified_patch_recall_delta),
            yes_no(row.failures.is_empty()),
            csv_escape(&row.failures.join("; ")),
        ));
    }
    fs::write(output.join("mosaic-baseline-comparison.csv"), csv)?;
    Ok(())
}

fn write_baseline_compare_report(
    output: &Path,
    arguments: &MosaicBaselineCompareArgs,
    rows: &[BenchmarkComparisonRow],
) -> AppResult<()> {
    let failures = rows.iter().filter(|row| !row.failures.is_empty()).count();
    let matched = rows.iter().filter(|row| row.status == "matched").count();
    let missing = rows
        .iter()
        .filter(|row| row.status == "missing-current")
        .count();
    let new = rows
        .iter()
        .filter(|row| row.status == "new-current")
        .count();
    let graph_changed = rows
        .iter()
        .filter(|row| row.graph_signature_changed)
        .count();
    let mut report = format!(
        "Mosaic benchmark baseline comparison\n====================================\n\nbaseline: {}\ncurrent: {}\nrows: {}\nmatched: {}\nmissing_current: {}\nnew_current: {}\ngraph_signature_changed: {}\nfailed_rows: {}\n\nthresholds:\n- max_bad_accepted_edge_increase: {}\n- max_edge_precision_drop: {:.4}\n- max_edge_recall_drop: {:.4}\n- max_recoverable_component_recall_drop: {:.4}\n- max_reconstruction_iou_drop: {:.4}\n- max_qualified_patch_recall_drop: {:.4}\n- fail_on_graph_signature_change: {}\n- allow_missing_runs: {}\n- allow_new_runs: {}\n{}\noutputs:\n- mosaic-baseline-comparison.csv\n- mosaic-baseline-comparison-report.txt\n",
        arguments.baseline.display(),
        arguments.current.display(),
        rows.len(),
        matched,
        missing,
        new,
        graph_changed,
        failures,
        arguments.max_bad_accepted_edge_increase,
        arguments.max_edge_precision_drop,
        arguments.max_edge_recall_drop,
        arguments.max_recoverable_component_recall_drop,
        arguments.max_reconstruction_iou_drop,
        arguments.max_qualified_patch_recall_drop,
        yes_no(arguments.fail_on_graph_signature_change),
        yes_no(arguments.allow_missing_runs),
        yes_no(arguments.allow_new_runs),
        program_arguments_report(),
    );
    if failures > 0 {
        report.push_str("\nfailed_rows:\n");
        for row in rows.iter().filter(|row| !row.failures.is_empty()) {
            report.push_str(&format!("- {}: {}\n", row.key, row.failures.join("; ")));
        }
    }
    fs::write(output.join("mosaic-baseline-comparison-report.txt"), report)?;
    Ok(())
}

fn optional_record_text<T>(record: &Option<BenchmarkSummaryRecord>, value: T) -> String
where
    T: Fn(&BenchmarkSummaryRecord) -> &str,
{
    record
        .as_ref()
        .map_or_else(String::new, |record| value(record).to_owned())
}

fn optional_signed_integer(value: Option<isize>) -> String {
    value.map_or_else(String::new, |value| value.to_string())
}

fn optional_delta(value: Option<f64>) -> String {
    value.map_or_else(String::new, |value| format!("{value:.4}"))
}

fn min_median_max(values: &[usize]) -> String {
    if values.is_empty() {
        return "0/0/0".to_owned();
    }
    let mut ordered = values.to_vec();
    ordered.sort_unstable();
    format!(
        "{}/{}/{}",
        ordered[0],
        ordered[ordered.len() / 2],
        ordered[ordered.len() - 1]
    )
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn maximum(values: &[f64]) -> Option<f64> {
    values.iter().copied().reduce(f64::max)
}

fn optional_decimal(value: Option<f64>) -> String {
    value.map(|value| format!("{value:.2}")).unwrap_or_default()
}
