use super::*;

use crate::common::{csv_escape, program_arguments_report, yes_no};

mod baseline;
mod batch;
mod benchmark;
mod csv;
mod run;

pub(super) use baseline::*;
pub(super) use batch::*;
pub(super) use benchmark::*;
pub(super) use csv::*;
pub(super) use run::*;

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
