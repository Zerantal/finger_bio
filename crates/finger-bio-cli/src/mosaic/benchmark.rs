use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rand::prelude::*;
use rayon::prelude::*;

use super::*;

#[derive(Clone)]
pub(super) struct BenchmarkCase {
    pub(super) name: String,
    pub(super) options: MosaicOptions,
}

pub(super) struct BenchmarkGateResult {
    pub(super) name: &'static str,
    pub(super) value: f64,
    pub(super) threshold: f64,
    pub(super) passed: bool,
}

#[derive(Clone)]
struct BenchmarkRunSpec {
    index: usize,
    total: usize,
    case: BenchmarkCase,
    identity: String,
    seed: u64,
    run_id: String,
    output: PathBuf,
}

#[derive(Clone, Debug)]
pub(super) struct BenchmarkSummaryRecord {
    pub(super) case_name: String,
    pub(super) identity: String,
    pub(super) seed: u64,
    pub(super) run_id: String,
    pub(super) graph_signature: String,
    pub(super) bad_accepted_edges: isize,
    pub(super) edge_precision: f64,
    pub(super) edge_recall: f64,
    pub(super) recoverable_component_recall: f64,
    pub(super) reconstruction_iou: f64,
    pub(super) qualified_patch_recall: f64,
}

#[derive(Clone, Debug)]
pub(super) struct BenchmarkComparisonRow {
    pub(super) key: String,
    pub(super) status: String,
    pub(super) baseline: Option<BenchmarkSummaryRecord>,
    pub(super) current: Option<BenchmarkSummaryRecord>,
    pub(super) bad_accepted_edge_delta: Option<isize>,
    pub(super) edge_precision_delta: Option<f64>,
    pub(super) edge_recall_delta: Option<f64>,
    pub(super) recoverable_component_recall_delta: Option<f64>,
    pub(super) reconstruction_iou_delta: Option<f64>,
    pub(super) qualified_patch_recall_delta: Option<f64>,
    pub(super) graph_signature_changed: bool,
    pub(super) failures: Vec<String>,
}

pub fn run_benchmark_command(arguments: &MosaicBenchmarkArgs) -> AppResult<()> {
    validate_options(&arguments.options)?;
    if arguments.benchmark_jobs == 0 {
        return Err("benchmark-jobs must be positive".into());
    }
    let params = if let Some(params_path) = &arguments.params {
        Some(crate::stitch::StitchParams::from_file(params_path)?)
    } else {
        None
    };
    let seeds = parse_seeds(&arguments.seeds)?;
    let sources = discover_sources(&arguments.options.inputs)?;
    let identities = select_benchmark_identities(
        &sources,
        &arguments.identity,
        arguments.identities,
        arguments.batch_seed,
    );
    if identities.is_empty() || seeds.is_empty() {
        return Err("benchmark requires at least one identity and seed".into());
    }
    let cases = benchmark_cases(arguments.suite, &arguments.options);
    fs::create_dir_all(&arguments.output_dir)?;
    let run_specs = benchmark_run_specs(&arguments.output_dir, &cases, &identities, &seeds);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(arguments.benchmark_jobs)
        .build()?;
    let mut indexed_rows = pool.install(|| {
        run_specs
            .par_iter()
            .map(|spec| run_benchmark_spec(spec, arguments.run_artifacts, params.as_ref()))
            .collect::<AppResult<Vec<_>>>()
    })?;
    indexed_rows.sort_by_key(|(index, _, _, _)| *index);
    let mut promotion_diagnostics = Vec::new();
    let rows = indexed_rows
        .into_iter()
        .map(|(_, case, row, diagnostics)| {
            promotion_diagnostics.extend(diagnostics);
            (case, row)
        })
        .collect::<Vec<_>>();
    let gates = benchmark_gate_results(arguments, &rows);
    write_benchmark_outputs(
        &arguments.output_dir,
        arguments.suite,
        &identities,
        &seeds,
        &cases,
        &rows,
        &promotion_diagnostics,
        &gates,
        arguments.run_artifacts,
        arguments.benchmark_jobs,
    )?;
    let failed_gates = gates.iter().filter(|gate| !gate.passed).count();
    println!(
        "mosaic benchmark complete: {}",
        arguments.output_dir.display()
    );
    println!("runs: {}", rows.len());
    println!("failed gates: {failed_gates}");
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("mosaic-benchmark-summary.csv")
            .display()
    );
    if failed_gates > 0 {
        return Err(format!("{failed_gates} mosaic benchmark gate(s) failed").into());
    }
    Ok(())
}

pub fn run_baseline_compare_command(arguments: &MosaicBaselineCompareArgs) -> AppResult<()> {
    fs::create_dir_all(&arguments.output_dir)?;
    let baseline = read_benchmark_summary(&arguments.baseline)?;
    let current = read_benchmark_summary(&arguments.current)?;
    let aggregate_failures =
        aggregate_benchmark_comparison_failures(arguments, &baseline, &current);
    let comparisons = compare_benchmark_summaries(arguments, &baseline, &current);
    write_baseline_compare_outputs(
        &arguments.output_dir,
        arguments,
        &comparisons,
        &aggregate_failures,
    )?;
    let failures = comparisons
        .iter()
        .filter(|comparison| !comparison.failures.is_empty())
        .count();
    let total_failures = failures + aggregate_failures.len();
    println!(
        "compared {} baseline run(s) with {} current run(s): {} row(s) failed, {} aggregate gate(s) failed",
        baseline.len(),
        current.len(),
        failures,
        aggregate_failures.len()
    );
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("mosaic-baseline-comparison.csv")
            .display()
    );
    if total_failures > 0 {
        return Err(format!("{total_failures} benchmark comparison gate(s) failed").into());
    }
    Ok(())
}

fn benchmark_run_specs(
    output_dir: &Path,
    cases: &[BenchmarkCase],
    identities: &[String],
    seeds: &[u64],
) -> Vec<BenchmarkRunSpec> {
    let total = cases.len() * identities.len() * seeds.len();
    let mut specs = Vec::with_capacity(total);
    for case in cases {
        for identity in identities {
            for seed in seeds {
                let run_id = format!(
                    "{}__{}__seed-{seed}",
                    safe_name(&case.name),
                    safe_name(identity)
                );
                specs.push(BenchmarkRunSpec {
                    index: specs.len(),
                    total,
                    case: case.clone(),
                    identity: identity.clone(),
                    seed: *seed,
                    output: output_dir.join(&run_id),
                    run_id,
                });
            }
        }
    }
    specs
}

fn run_benchmark_spec(
    spec: &BenchmarkRunSpec,
    run_artifacts: bool,
    params: Option<&crate::stitch::StitchParams>,
) -> AppResult<(
    usize,
    BenchmarkCase,
    SummaryRow,
    Vec<TopologyPromotionDiagnostic>,
)> {
    println!(
        "[{}/{}] mosaic-benchmark {} {} seed={}",
        spec.index + 1,
        spec.total,
        spec.case.name,
        spec.identity,
        spec.seed
    );
    let result = run_simulation(
        &spec.case.options,
        Some(&spec.identity),
        spec.seed,
        &spec.output,
        true,
        run_artifacts,
        params,
    )?;
    let row = summary_row(
        &spec.run_id,
        &spec.identity,
        spec.seed,
        &spec.output,
        &result,
        &spec.case.options,
    );
    let promotion_diagnostics = topology_promotion_diagnostics(
        &result,
        &spec.case.options,
        &spec.case.name,
        &spec.run_id,
        &spec.identity,
        spec.seed,
    );
    println!(
        "  [{}] precision={:.3} recall={:.3} bad={} estimated={}/{} largest={} runtime_s={:.2}",
        spec.run_id,
        row.edge_precision,
        row.edge_recall,
        row.bad_accepted_edges,
        row.estimated_patches,
        row.patches,
        row.largest_component,
        row.runtime_seconds
    );
    Ok((spec.index, spec.case.clone(), row, promotion_diagnostics))
}

fn select_benchmark_identities(
    sources: &[SourceImage],
    explicit: &[String],
    limit: usize,
    batch_seed: u64,
) -> Vec<String> {
    let mut identities = if explicit.is_empty() {
        let mut values: Vec<_> = group_sources(sources).into_keys().collect();
        values.sort();
        values.shuffle(&mut StdRng::seed_from_u64(batch_seed));
        values.truncate(limit);
        values
    } else {
        explicit.to_vec()
    };
    identities.dedup();
    identities
}

fn benchmark_cases(suite: MosaicBenchmarkSuite, base: &MosaicOptions) -> Vec<BenchmarkCase> {
    match suite {
        MosaicBenchmarkSuite::Configured => vec![BenchmarkCase {
            name: "configured".to_owned(),
            options: configured_benchmark_options(base),
        }],
        MosaicBenchmarkSuite::Core => vec![
            BenchmarkCase {
                name: "random-hybrid".to_owned(),
                options: benchmark_case_options(
                    base,
                    Some(SampleMode::Random),
                    Some(DescriptorChoice::Hybrid),
                    base.patches.or(Some(20)),
                    0,
                ),
            },
            BenchmarkCase {
                name: "random-structural".to_owned(),
                options: benchmark_case_options(
                    base,
                    Some(SampleMode::Random),
                    Some(DescriptorChoice::Structural),
                    base.patches.or(Some(20)),
                    1,
                ),
            },
            BenchmarkCase {
                name: "grid-hybrid".to_owned(),
                options: benchmark_case_options(
                    base,
                    Some(SampleMode::Grid),
                    Some(DescriptorChoice::Hybrid),
                    base.patches.or(Some(20)),
                    2,
                ),
            },
        ],
        MosaicBenchmarkSuite::DescriptorModes => [
            DescriptorChoice::Random,
            DescriptorChoice::Context,
            DescriptorChoice::Hybrid,
            DescriptorChoice::Profile,
            DescriptorChoice::Structural,
        ]
        .iter()
        .enumerate()
        .map(|(index, descriptor_mode)| BenchmarkCase {
            name: format!("random-{}", descriptor_choice_name(*descriptor_mode)),
            options: benchmark_case_options(
                base,
                Some(SampleMode::Random),
                Some(*descriptor_mode),
                base.patches.or(Some(20)),
                index as u64,
            ),
        })
        .collect(),
    }
}

fn configured_benchmark_options(base: &MosaicOptions) -> MosaicOptions {
    let mut options = base.clone();
    if options.patch_order_seed.is_none() {
        options.patch_order_seed = Some(0xB3A5_EED0_u64);
    }
    options
}

fn benchmark_case_options(
    base: &MosaicOptions,
    sample_mode: Option<SampleMode>,
    descriptor_mode: Option<DescriptorChoice>,
    patches: Option<usize>,
    order_offset: u64,
) -> MosaicOptions {
    let mut options = base.clone();
    if let Some(sample_mode) = sample_mode {
        options.sample_mode = sample_mode;
    }
    if let Some(descriptor_mode) = descriptor_mode {
        options.descriptor_mode = descriptor_mode;
    }
    if let Some(patches) = patches {
        options.patches = Some(patches);
    }
    options.image_assisted = false;
    options.no_descriptor_visuals = true;
    options.descriptor_visuals = false;
    if options.patch_order_seed.is_none() {
        options.patch_order_seed = Some(0xB3A5_EED0_u64 + order_offset);
    }
    options
}

fn benchmark_gate_results(
    arguments: &MosaicBenchmarkArgs,
    rows: &[(BenchmarkCase, SummaryRow)],
) -> Vec<BenchmarkGateResult> {
    let mut gates = Vec::new();
    let correct_total = rows
        .iter()
        .map(|(_, row)| row.correct_accepted_edges)
        .sum::<usize>();
    let bad_total = rows
        .iter()
        .map(|(_, row)| row.bad_accepted_edges)
        .sum::<usize>();
    let overlapping_total = rows
        .iter()
        .map(|(_, row)| row.overlapping_pairs)
        .sum::<usize>();
    if let Some(threshold) = arguments.min_edge_precision {
        let value = safe_ratio(correct_total as f64, (correct_total + bad_total) as f64);
        gates.push(BenchmarkGateResult {
            name: "min_edge_precision",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.min_edge_recall {
        let value = safe_ratio(correct_total as f64, overlapping_total as f64);
        gates.push(BenchmarkGateResult {
            name: "min_edge_recall",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.max_bad_accepted_edges {
        let value = bad_total as f64;
        gates.push(BenchmarkGateResult {
            name: "max_bad_accepted_edges",
            value,
            threshold: threshold as f64,
            passed: bad_total <= threshold,
        });
    }
    if let Some(threshold) = arguments.min_recoverable_component_recall {
        let value = rows
            .iter()
            .map(|(_, row)| row.recoverable_component_recall)
            .sum::<f64>()
            / rows.len().max(1) as f64;
        gates.push(BenchmarkGateResult {
            name: "min_recoverable_component_recall",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.min_reconstruction_iou {
        let value = rows
            .iter()
            .map(|(_, row)| row.coverage.reconstruction_iou)
            .sum::<f64>()
            / rows.len().max(1) as f64;
        gates.push(BenchmarkGateResult {
            name: "min_reconstruction_iou",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.min_qualified_patch_recall {
        let value = rows
            .iter()
            .map(|(_, row)| {
                safe_ratio(
                    row.coverage.placed_qualified_patches as f64,
                    row.coverage.qualified_patches as f64,
                )
            })
            .sum::<f64>()
            / rows.len().max(1) as f64;
        gates.push(BenchmarkGateResult {
            name: "min_qualified_patch_recall",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    gates
}

fn read_benchmark_summary(path: &Path) -> AppResult<Vec<BenchmarkSummaryRecord>> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .trim(csv::Trim::All)
        .from_path(path)?;
    let headers = reader.headers()?.clone();
    let mut records = Vec::new();
    for (record_index, record) in reader.records().enumerate() {
        let record = record?;
        if record.iter().all(str::is_empty) {
            continue;
        }
        records.push(BenchmarkSummaryRecord {
            case_name: benchmark_summary_field(path, record_index, &headers, &record, "case")?
                .to_owned(),
            identity: benchmark_summary_field(path, record_index, &headers, &record, "identity")?
                .to_owned(),
            seed: benchmark_summary_field(path, record_index, &headers, &record, "seed")?
                .parse()?,
            run_id: benchmark_summary_field(path, record_index, &headers, &record, "run_id")?
                .to_owned(),
            graph_signature: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "graph_signature",
            )?
            .to_owned(),
            bad_accepted_edges: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "bad_accepted_edges",
            )?
            .parse()?,
            edge_precision: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "edge_precision",
            )?
            .parse()?,
            edge_recall: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "edge_recall",
            )?
            .parse()?,
            recoverable_component_recall: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "recoverable_component_recall",
            )?
            .parse()?,
            reconstruction_iou: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "reconstruction_iou",
            )?
            .parse()?,
            qualified_patch_recall: benchmark_summary_field(
                path,
                record_index,
                &headers,
                &record,
                "qualified_patch_recall",
            )?
            .parse()?,
        });
    }
    Ok(records)
}

fn benchmark_summary_field<'a>(
    path: &Path,
    record_index: usize,
    headers: &csv::StringRecord,
    record: &'a csv::StringRecord,
    name: &str,
) -> AppResult<&'a str> {
    let index = headers
        .iter()
        .position(|header| header == name)
        .ok_or_else(|| format!("{} missing required column {name:?}", path.display()))?;
    record.get(index).ok_or_else(|| {
        format!(
            "{}:{} missing value for required column {name:?}",
            path.display(),
            record_index + 2
        )
        .into()
    })
}

fn compare_benchmark_summaries(
    arguments: &MosaicBaselineCompareArgs,
    baseline: &[BenchmarkSummaryRecord],
    current: &[BenchmarkSummaryRecord],
) -> Vec<BenchmarkComparisonRow> {
    let mut baseline_by_key = HashMap::new();
    for record in baseline {
        baseline_by_key.insert(benchmark_record_key(record), record.clone());
    }
    let mut current_by_key = HashMap::new();
    for record in current {
        current_by_key.insert(benchmark_record_key(record), record.clone());
    }
    let mut keys = baseline_by_key.keys().cloned().collect::<Vec<_>>();
    for key in current_by_key.keys() {
        if !baseline_by_key.contains_key(key) {
            keys.push(key.clone());
        }
    }
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .map(|key| {
            let baseline_record = baseline_by_key.get(&key).cloned();
            let current_record = current_by_key.get(&key).cloned();
            compare_benchmark_record_pair(arguments, key, baseline_record, current_record)
        })
        .collect()
}

fn aggregate_benchmark_comparison_failures(
    arguments: &MosaicBaselineCompareArgs,
    baseline: &[BenchmarkSummaryRecord],
    current: &[BenchmarkSummaryRecord],
) -> Vec<String> {
    let baseline_bad_total = baseline
        .iter()
        .map(|record| record.bad_accepted_edges)
        .sum::<isize>();
    let current_bad_total = current
        .iter()
        .map(|record| record.bad_accepted_edges)
        .sum::<isize>();
    let aggregate_bad_delta = current_bad_total - baseline_bad_total;
    if aggregate_bad_delta > arguments.max_bad_accepted_edge_increase {
        vec![format!(
            "aggregate bad accepted edge increase {aggregate_bad_delta} exceeds allowed {}",
            arguments.max_bad_accepted_edge_increase
        )]
    } else {
        Vec::new()
    }
}

fn compare_benchmark_record_pair(
    arguments: &MosaicBaselineCompareArgs,
    key: String,
    baseline: Option<BenchmarkSummaryRecord>,
    current: Option<BenchmarkSummaryRecord>,
) -> BenchmarkComparisonRow {
    let mut failures = Vec::new();
    let mut status = "matched".to_owned();
    let (
        bad_accepted_edge_delta,
        edge_precision_delta,
        edge_recall_delta,
        recoverable_component_recall_delta,
        reconstruction_iou_delta,
        qualified_patch_recall_delta,
        graph_signature_changed,
    ) = if let (Some(baseline), Some(current)) = (&baseline, &current) {
        let graph_signature_changed = baseline.graph_signature != current.graph_signature;
        let bad_delta = current.bad_accepted_edges - baseline.bad_accepted_edges;
        if bad_delta > arguments.max_bad_accepted_edge_increase {
            failures.push(format!(
                "bad accepted edges increased by {bad_delta}, allowed {}",
                arguments.max_bad_accepted_edge_increase
            ));
        }
        let precision_delta = current.edge_precision - baseline.edge_precision;
        check_metric_drop(
            &mut failures,
            "edge_precision",
            precision_delta,
            arguments.max_edge_precision_drop,
        );
        let recall_delta = current.edge_recall - baseline.edge_recall;
        check_metric_drop(
            &mut failures,
            "edge_recall",
            recall_delta,
            arguments.max_edge_recall_drop,
        );
        let recoverable_delta =
            current.recoverable_component_recall - baseline.recoverable_component_recall;
        check_metric_drop(
            &mut failures,
            "recoverable_component_recall",
            recoverable_delta,
            arguments.max_recoverable_component_recall_drop,
        );
        let iou_delta = current.reconstruction_iou - baseline.reconstruction_iou;
        check_metric_drop(
            &mut failures,
            "reconstruction_iou",
            iou_delta,
            arguments.max_reconstruction_iou_drop,
        );
        let qualified_delta = current.qualified_patch_recall - baseline.qualified_patch_recall;
        check_metric_drop(
            &mut failures,
            "qualified_patch_recall",
            qualified_delta,
            arguments.max_qualified_patch_recall_drop,
        );
        if arguments.fail_on_graph_signature_change && graph_signature_changed {
            failures.push("graph signature changed".to_owned());
        }
        (
            Some(bad_delta),
            Some(precision_delta),
            Some(recall_delta),
            Some(recoverable_delta),
            Some(iou_delta),
            Some(qualified_delta),
            graph_signature_changed,
        )
    } else {
        match (&baseline, &current) {
            (Some(_), None) => {
                status = "missing-current".to_owned();
                if !arguments.allow_missing_runs {
                    failures.push("baseline run missing from current summary".to_owned());
                }
            }
            (None, Some(_)) => {
                status = "new-current".to_owned();
                if !arguments.allow_new_runs {
                    failures.push("current run missing from baseline summary".to_owned());
                }
            }
            (None, None) => unreachable!("comparison key must have at least one side"),
            (Some(_), Some(_)) => unreachable!("matched case handled above"),
        }
        (None, None, None, None, None, None, false)
    };
    BenchmarkComparisonRow {
        key,
        status,
        baseline,
        current,
        bad_accepted_edge_delta,
        edge_precision_delta,
        edge_recall_delta,
        recoverable_component_recall_delta,
        reconstruction_iou_delta,
        qualified_patch_recall_delta,
        graph_signature_changed,
        failures,
    }
}

fn check_metric_drop(failures: &mut Vec<String>, name: &str, delta: f64, allowed_drop: f64) {
    if delta < -allowed_drop {
        failures.push(format!(
            "{name} dropped by {:.4}, allowed {:.4}",
            -delta, allowed_drop
        ));
    }
}

fn benchmark_record_key(record: &BenchmarkSummaryRecord) -> String {
    format!("{}|{}|{}", record.case_name, record.identity, record.seed)
}
