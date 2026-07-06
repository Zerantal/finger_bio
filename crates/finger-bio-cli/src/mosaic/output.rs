use super::*;

use crate::common::{csv_escape, program_arguments_report, yes_no};

mod batch;
mod benchmark;
mod csv;
mod run;

pub(super) use batch::*;
pub(super) use benchmark::*;
pub(super) use csv::*;
pub(super) use run::*;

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
