use std::fs;
use std::path::{Path, PathBuf};

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TopologyExpectedStatus {
    Accepted,
    Absent,
    Rejected,
    Soft,
    Any,
    OrdinaryEndpoint,
    BorderEndpoint,
    UncertainEndpoint,
}

#[derive(Clone, Debug)]
struct TopologyExpectation {
    case_id: String,
    frame: String,
    kind: RidgeTopologyKind,
    x: f64,
    y: f64,
    tolerance: f64,
    expected: TopologyExpectedStatus,
    notes: String,
}

#[derive(Clone, Debug)]
struct TopologyEvalResult {
    expectation: TopologyExpectation,
    passed: bool,
    hard_matches: usize,
    endpoint_matches: usize,
    rejection_matches: usize,
    soft_matches: usize,
    nearest_hard_distance: Option<f64>,
    nearest_endpoint_distance: Option<f64>,
    nearest_rejection_distance: Option<f64>,
    nearest_soft_distance: Option<f64>,
    endpoint_match_classes: String,
    failure: String,
}

pub fn run_topology_eval_command(arguments: &TopologyEvalArgs) -> AppResult<()> {
    let expectations = read_topology_expectations(&arguments.expectations)?;
    if expectations.is_empty() {
        return Err(format!(
            "no topology expectations found in {}",
            arguments.expectations.display()
        )
        .into());
    }
    let frame_paths = discover_frame_paths(&arguments.inputs)?;
    fs::create_dir_all(&arguments.output_dir)?;
    let topology_polarity = if arguments.invert_topology_polarity {
        TopologyPolarity::DarkLines
    } else {
        TopologyPolarity::BrightLines
    };
    let frames = load_frames(
        &frame_paths,
        frame_feature_config(
            arguments.descriptor_mode,
            FrameFeatureOptions {
                max_features: arguments.max_features,
                min_response_percentile: arguments.min_response_pct,
                min_coherence: arguments.min_coherence,
                nonmax_radius: arguments.nonmax_radius,
                ridge_foreground: arguments.ridge_foreground,
                topology_polarity,
                topology_thinning: arguments.topology_thinning,
                topology_thinning_scale: arguments.topology_thinning_scale,
            },
        ),
    )?;
    let topology_feature_source = requested_topology_feature_source(
        arguments.use_legacy_topology,
        arguments.use_ridgemap_topology,
    );
    let results = evaluate_topology_expectations(&frames, &expectations, topology_feature_source);
    write_topology_eval_outputs(
        &arguments.output_dir,
        &arguments.expectations,
        &frame_paths,
        topology_polarity,
        arguments.topology_thinning,
        arguments.topology_thinning_scale,
        topology_feature_source,
        &results,
    )?;
    let failures = results.iter().filter(|result| !result.passed).count();
    println!(
        "evaluated {} topology expectation(s): {} passed, {} failed",
        results.len(),
        results.len().saturating_sub(failures),
        failures
    );
    println!(
        "wrote {}",
        arguments.output_dir.join("topology-eval.csv").display()
    );
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("topology-eval-report.txt")
            .display()
    );
    if failures > 0 {
        return Err(format!("{failures} topology expectation(s) failed").into());
    }
    Ok(())
}

fn read_topology_expectations(path: &Path) -> AppResult<Vec<TopologyExpectation>> {
    let mut reader = csv::ReaderBuilder::new()
        .comment(Some(b'#'))
        .flexible(true)
        .has_headers(false)
        .trim(csv::Trim::All)
        .from_path(path)?;
    let mut expectations = Vec::new();
    for (record_index, record) in reader.records().enumerate() {
        let record = record?;
        if record.iter().all(str::is_empty) {
            continue;
        }
        if expectations.is_empty()
            && record
                .get(0)
                .is_some_and(|field| field.eq_ignore_ascii_case("case_id"))
        {
            continue;
        }
        if record.len() < 7 {
            return Err(format!(
                "{}:{} expected at least 7 CSV fields, got {}",
                path.display(),
                record_index + 1,
                record.len()
            )
            .into());
        }
        expectations.push(TopologyExpectation {
            case_id: topology_expectation_field(path, record_index, &record, 0)?.to_owned(),
            frame: topology_expectation_field(path, record_index, &record, 1)?.to_owned(),
            kind: parse_topology_kind(topology_expectation_field(path, record_index, &record, 2)?)
                .map_err(|message| {
                    format!(
                        "{}:{} invalid kind: {message}",
                        path.display(),
                        record_index + 1
                    )
                })?,
            x: topology_expectation_field(path, record_index, &record, 3)?
                .parse()
                .map_err(|error| {
                    format!(
                        "{}:{} invalid x coordinate: {error}",
                        path.display(),
                        record_index + 1
                    )
                })?,
            y: topology_expectation_field(path, record_index, &record, 4)?
                .parse()
                .map_err(|error| {
                    format!(
                        "{}:{} invalid y coordinate: {error}",
                        path.display(),
                        record_index + 1
                    )
                })?,
            tolerance: topology_expectation_field(path, record_index, &record, 5)?
                .parse()
                .map_err(|error| {
                    format!(
                        "{}:{} invalid tolerance: {error}",
                        path.display(),
                        record_index + 1
                    )
                })?,
            expected: parse_topology_expected_status(topology_expectation_field(
                path,
                record_index,
                &record,
                6,
            )?)
            .map_err(|message| {
                format!(
                    "{}:{} invalid expected status: {message}",
                    path.display(),
                    record_index + 1
                )
            })?,
            notes: record.get(7).unwrap_or_default().to_owned(),
        });
    }
    Ok(expectations)
}

fn topology_expectation_field<'a>(
    path: &Path,
    record_index: usize,
    record: &'a csv::StringRecord,
    index: usize,
) -> AppResult<&'a str> {
    record.get(index).ok_or_else(|| {
        format!(
            "{}:{} missing required field {}",
            path.display(),
            record_index + 1,
            index + 1
        )
        .into()
    })
}

fn parse_topology_kind(value: &str) -> Result<RidgeTopologyKind, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "ending" | "endpoint" => Ok(RidgeTopologyKind::Ending),
        "bifurcation" | "junction" | "branch" => Ok(RidgeTopologyKind::Bifurcation),
        "spur" => Ok(RidgeTopologyKind::Spur),
        "gap" => Ok(RidgeTopologyKind::Gap),
        other => Err(format!(
            "{other:?}; expected ending, bifurcation, spur, or gap"
        )),
    }
}

fn parse_topology_expected_status(value: &str) -> Result<TopologyExpectedStatus, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "accepted" | "hard" => Ok(TopologyExpectedStatus::Accepted),
        "absent" | "missing" => Ok(TopologyExpectedStatus::Absent),
        "rejected" | "rejection" => Ok(TopologyExpectedStatus::Rejected),
        "soft" => Ok(TopologyExpectedStatus::Soft),
        "any" | "present" => Ok(TopologyExpectedStatus::Any),
        "ordinary" | "ordinary_endpoint" => Ok(TopologyExpectedStatus::OrdinaryEndpoint),
        "border" | "border_truncated" | "border_endpoint" => {
            Ok(TopologyExpectedStatus::BorderEndpoint)
        }
        "uncertain" | "uncertainty_truncated" | "uncertain_endpoint" => {
            Ok(TopologyExpectedStatus::UncertainEndpoint)
        }
        other => Err(format!(
            "{other:?}; expected accepted, absent, rejected, soft, any, ordinary, border, or uncertain"
        )),
    }
}

fn topology_expected_status_name(value: TopologyExpectedStatus) -> &'static str {
    match value {
        TopologyExpectedStatus::Accepted => "accepted",
        TopologyExpectedStatus::Absent => "absent",
        TopologyExpectedStatus::Rejected => "rejected",
        TopologyExpectedStatus::Soft => "soft",
        TopologyExpectedStatus::Any => "any",
        TopologyExpectedStatus::OrdinaryEndpoint => "ordinary",
        TopologyExpectedStatus::BorderEndpoint => "border",
        TopologyExpectedStatus::UncertainEndpoint => "uncertain",
    }
}

fn evaluate_topology_expectations(
    frames: &[FrameInput],
    expectations: &[TopologyExpectation],
    topology_feature_source: TopologyFeatureSource,
) -> Vec<TopologyEvalResult> {
    expectations
        .iter()
        .cloned()
        .map(|expectation| {
            evaluate_topology_expectation(frames, expectation, topology_feature_source)
        })
        .collect()
}

fn evaluate_topology_expectation(
    frames: &[FrameInput],
    expectation: TopologyExpectation,
    topology_feature_source: TopologyFeatureSource,
) -> TopologyEvalResult {
    let Some(frame_index) = frames
        .iter()
        .enumerate()
        .find_map(|(index, _)| (frame_name(index) == expectation.frame).then_some(index))
    else {
        return TopologyEvalResult {
            expectation,
            passed: false,
            hard_matches: 0,
            endpoint_matches: 0,
            rejection_matches: 0,
            soft_matches: 0,
            nearest_hard_distance: None,
            nearest_endpoint_distance: None,
            nearest_rejection_distance: None,
            nearest_soft_distance: None,
            endpoint_match_classes: String::new(),
            failure: "frame not found".to_owned(),
        };
    };
    let frame = &frames[frame_index];
    let hard_distances = topology_events_for_frame(frame, topology_feature_source)
        .iter()
        .filter(|event| event.kind == expectation.kind)
        .map(|event| point_distance(event.x, event.y, expectation.x, expectation.y))
        .collect::<Vec<_>>();
    let endpoint_distances = if expectation.kind == RidgeTopologyKind::Ending {
        topology_endpoints_for_frame(frame, topology_feature_source)
            .iter()
            .map(|event| point_distance(event.x, event.y, expectation.x, expectation.y))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let rejection_distances = if expectation.kind == RidgeTopologyKind::Bifurcation {
        frame
            .topology_junction_rejections
            .iter()
            .map(|event| point_distance(event.x, event.y, expectation.x, expectation.y))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let soft_distances = topology_soft_for_frame(frame, topology_feature_source)
        .iter()
        .filter(|event| soft_event_matches_hard_kind(event.kind, expectation.kind))
        .map(|event| point_distance(event.x, event.y, expectation.x, expectation.y))
        .collect::<Vec<_>>();
    let hard_matches = count_within_tolerance(&hard_distances, expectation.tolerance);
    let endpoint_matches = count_within_tolerance(&endpoint_distances, expectation.tolerance);
    let rejection_matches = count_within_tolerance(&rejection_distances, expectation.tolerance);
    let soft_matches = count_within_tolerance(&soft_distances, expectation.tolerance);
    let nearest_hard_distance = nearest_distance(&hard_distances);
    let nearest_endpoint_distance = nearest_distance(&endpoint_distances);
    let nearest_rejection_distance = nearest_distance(&rejection_distances);
    let nearest_soft_distance = nearest_distance(&soft_distances);
    let endpoint_match_classes =
        endpoint_match_classes(frame, expectation.x, expectation.y, expectation.tolerance);
    let (passed, failure) = match expectation.expected {
        TopologyExpectedStatus::Accepted => {
            if hard_matches + endpoint_matches > 0 {
                (true, String::new())
            } else {
                (
                    false,
                    if expectation.kind == RidgeTopologyKind::Ending {
                        "no accepted hard ending or endpoint within tolerance".to_owned()
                    } else {
                        "no accepted hard topology event within tolerance".to_owned()
                    },
                )
            }
        }
        TopologyExpectedStatus::Absent => {
            if hard_matches + endpoint_matches == 0 {
                (true, String::new())
            } else {
                (
                    false,
                    if expectation.kind == RidgeTopologyKind::Ending {
                        "unexpected accepted hard ending or endpoint within tolerance".to_owned()
                    } else {
                        "unexpected accepted hard topology event within tolerance".to_owned()
                    },
                )
            }
        }
        TopologyExpectedStatus::Rejected => {
            if hard_matches == 0 && rejection_matches > 0 {
                (true, String::new())
            } else if hard_matches > 0 {
                (
                    false,
                    "expected rejection, but hard topology accepted this event".to_owned(),
                )
            } else {
                (false, "no topology rejection within tolerance".to_owned())
            }
        }
        TopologyExpectedStatus::Soft => {
            if soft_matches + endpoint_matches > 0 {
                (true, String::new())
            } else {
                (
                    false,
                    if expectation.kind == RidgeTopologyKind::Ending {
                        "no soft topology event or endpoint within tolerance".to_owned()
                    } else {
                        "no soft topology event within tolerance".to_owned()
                    },
                )
            }
        }
        TopologyExpectedStatus::Any => {
            if hard_matches + endpoint_matches + rejection_matches + soft_matches > 0 {
                (true, String::new())
            } else {
                (
                    false,
                    "no hard, endpoint, rejected, or soft event within tolerance".to_owned(),
                )
            }
        }
        TopologyExpectedStatus::OrdinaryEndpoint => endpoint_class_expectation(
            frame,
            RidgeEndpointClass::Ordinary,
            expectation.x,
            expectation.y,
            expectation.tolerance,
        ),
        TopologyExpectedStatus::BorderEndpoint => endpoint_class_expectation(
            frame,
            RidgeEndpointClass::BorderTruncated,
            expectation.x,
            expectation.y,
            expectation.tolerance,
        ),
        TopologyExpectedStatus::UncertainEndpoint => endpoint_class_expectation(
            frame,
            RidgeEndpointClass::UncertaintyTruncated,
            expectation.x,
            expectation.y,
            expectation.tolerance,
        ),
    };
    TopologyEvalResult {
        expectation,
        passed,
        hard_matches,
        endpoint_matches,
        rejection_matches,
        soft_matches,
        nearest_hard_distance,
        nearest_endpoint_distance,
        nearest_rejection_distance,
        nearest_soft_distance,
        endpoint_match_classes,
        failure,
    }
}

fn endpoint_match_classes(frame: &FrameInput, x: f64, y: f64, tolerance: f64) -> String {
    frame
        .topology_endpoints
        .iter()
        .filter(|endpoint| point_distance(endpoint.x, endpoint.y, x, y) <= tolerance)
        .map(|endpoint| endpoint_class_name(endpoint.class))
        .collect::<Vec<_>>()
        .join(";")
}

fn endpoint_class_expectation(
    frame: &FrameInput,
    expected_class: RidgeEndpointClass,
    x: f64,
    y: f64,
    tolerance: f64,
) -> (bool, String) {
    let matched = frame.topology_endpoints.iter().any(|endpoint| {
        endpoint.class == expected_class
            && point_distance(endpoint.x, endpoint.y, x, y) <= tolerance
    });
    if matched {
        (true, String::new())
    } else {
        (
            false,
            format!(
                "no {} endpoint within tolerance",
                endpoint_class_name(expected_class)
            ),
        )
    }
}

fn soft_event_matches_hard_kind(soft: SoftTopologyKind, hard: RidgeTopologyKind) -> bool {
    matches!(
        (soft, hard),
        (SoftTopologyKind::Continuation, RidgeTopologyKind::Gap)
            | (SoftTopologyKind::Junction, RidgeTopologyKind::Bifurcation)
            | (SoftTopologyKind::Junction, RidgeTopologyKind::Spur)
    )
}

fn count_within_tolerance(distances: &[f64], tolerance: f64) -> usize {
    distances
        .iter()
        .filter(|distance| **distance <= tolerance)
        .count()
}

fn nearest_distance(distances: &[f64]) -> Option<f64> {
    distances.iter().copied().reduce(f64::min)
}

fn point_distance(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
}

fn write_topology_eval_outputs(
    output_dir: &Path,
    expectations_path: &Path,
    frame_paths: &[PathBuf],
    topology_polarity: TopologyPolarity,
    topology_thinning: TopologyThinningChoice,
    topology_thinning_scale: usize,
    topology_feature_source: TopologyFeatureSource,
    results: &[TopologyEvalResult],
) -> AppResult<()> {
    write_topology_eval_csv(output_dir, results)?;
    write_topology_eval_report(
        output_dir,
        expectations_path,
        frame_paths,
        topology_polarity,
        topology_thinning,
        topology_thinning_scale,
        topology_feature_source,
        results,
    )?;
    Ok(())
}

fn write_topology_eval_csv(output_dir: &Path, results: &[TopologyEvalResult]) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-eval.csv"))?;
    writer.write_record([
        "case_id",
        "frame",
        "kind",
        "x",
        "y",
        "tolerance",
        "expected",
        "passed",
        "hard_matches",
        "endpoint_matches",
        "rejection_matches",
        "soft_matches",
        "nearest_hard_distance",
        "nearest_endpoint_distance",
        "nearest_rejection_distance",
        "nearest_soft_distance",
        "endpoint_match_classes",
        "failure",
        "notes",
    ])?;
    for result in results {
        let expectation = &result.expectation;
        writer.write_record([
            expectation.case_id.clone(),
            expectation.frame.clone(),
            topology_kind_name(expectation.kind).to_owned(),
            format!("{:.1}", expectation.x),
            format!("{:.1}", expectation.y),
            format!("{:.1}", expectation.tolerance),
            topology_expected_status_name(expectation.expected).to_owned(),
            yes_no(result.passed).to_owned(),
            result.hard_matches.to_string(),
            result.endpoint_matches.to_string(),
            result.rejection_matches.to_string(),
            result.soft_matches.to_string(),
            format_optional_distance(result.nearest_hard_distance),
            format_optional_distance(result.nearest_endpoint_distance),
            format_optional_distance(result.nearest_rejection_distance),
            format_optional_distance(result.nearest_soft_distance),
            result.endpoint_match_classes.clone(),
            result.failure.clone(),
            expectation.notes.clone(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn write_topology_eval_report(
    output_dir: &Path,
    expectations_path: &Path,
    frame_paths: &[PathBuf],
    topology_polarity: TopologyPolarity,
    topology_thinning: TopologyThinningChoice,
    topology_thinning_scale: usize,
    topology_feature_source: TopologyFeatureSource,
    results: &[TopologyEvalResult],
) -> AppResult<()> {
    let failures = results.iter().filter(|result| !result.passed).count();
    let mut report = format!(
        "Topology regression report\n==========================\n\nexpectations: {}\ntopology_polarity: {}\ntopology_thinning: {}\ntopology_thinning_scale: {}\ntopology_feature_source: {}\nframes: {}\nexpectations_evaluated: {}\npassed: {}\nfailed: {}\n\noutputs:\n- topology-eval.csv\n- topology-eval-report.txt\n",
        expectations_path.display(),
        topology_polarity_name(topology_polarity),
        topology_thinning_choice_name(topology_thinning),
        topology_thinning_scale,
        topology_feature_source_name(topology_feature_source),
        frame_paths.len(),
        results.len(),
        results.len().saturating_sub(failures),
        failures,
    );
    report.push_str(&program_arguments_report());
    if failures > 0 {
        report.push_str("\nfailed_expectations:\n");
        for result in results.iter().filter(|result| !result.passed) {
            let expectation = &result.expectation;
            report.push_str(&format!(
                "- {} {} {} at ({:.1}, {:.1}) expected {}: {}\n",
                expectation.case_id,
                expectation.frame,
                topology_kind_name(expectation.kind),
                expectation.x,
                expectation.y,
                topology_expected_status_name(expectation.expected),
                result.failure,
            ));
        }
    }
    fs::write(output_dir.join("topology-eval-report.txt"), report)?;
    Ok(())
}

fn format_optional_distance(value: Option<f64>) -> String {
    value.map_or_else(String::new, |distance| format!("{distance:.2}"))
}
