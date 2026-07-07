use std::collections::HashMap;
use std::path::Path;

use finger_bio_core::{MosaicEdge, SimilarityTransform};

use super::{
    AppResult, FrameInput, frame_name, frame_topology_evidence, topology_promotion_config, yes_no,
};
use crate::topology_common::{topology_anchor_descriptors_for, topology_anchors_by_item};
use finger_bio_core::topology_hypothesis_stats;

#[derive(Clone, Debug)]
struct GroundTruthPair {
    a_label: String,
    b_label: String,
    a: usize,
    b: usize,
    x_offset_b_in_a: f64,
    y_offset_b_in_a: f64,
    relative_rotation_b_minus_a_degrees: f64,
    expected_a_to_b: SimilarityTransform,
    confidence: String,
    cluster: String,
    notes: String,
}

#[derive(Clone, Debug)]
struct GroundTruthRow {
    a_label: String,
    b_label: String,
    x_offset_b_in_a: f64,
    y_offset_b_in_a: f64,
    relative_rotation_b_minus_a_degrees: f64,
    confidence: String,
    cluster: String,
    notes: String,
}

pub(super) fn write_frame_ground_truth_report(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    ground_truth_csv: &Path,
) -> AppResult<()> {
    let aliases = frame_aliases(frames);
    let rows = read_ground_truth_rows(ground_truth_csv)?;
    let mut skipped = Vec::new();
    let mut pairs = Vec::new();
    for row in rows {
        let Some(&a) = aliases.get(&normalize_label(&row.a_label)) else {
            skipped.push(format!(
                "{}↔{}: unknown label {}",
                row.a_label, row.b_label, row.a_label
            ));
            continue;
        };
        let Some(&b) = aliases.get(&normalize_label(&row.b_label)) else {
            skipped.push(format!(
                "{}↔{}: unknown label {}",
                row.a_label, row.b_label, row.b_label
            ));
            continue;
        };
        if a == b {
            skipped.push(format!(
                "{}↔{}: labels map to the same frame",
                row.a_label, row.b_label
            ));
            continue;
        }
        let expected_a_to_b = expected_transform_from_manual_offset(
            row.x_offset_b_in_a,
            row.y_offset_b_in_a,
            row.relative_rotation_b_minus_a_degrees,
        );
        pairs.push(GroundTruthPair {
            a_label: row.a_label,
            b_label: row.b_label,
            a,
            b,
            x_offset_b_in_a: row.x_offset_b_in_a,
            y_offset_b_in_a: row.y_offset_b_in_a,
            relative_rotation_b_minus_a_degrees: row.relative_rotation_b_minus_a_degrees,
            expected_a_to_b,
            confidence: row.confidence,
            cluster: row.cluster,
            notes: row.notes,
        });
    }

    write_ground_truth_pairwise_csv(output_dir, frames, edges, &pairs)?;
    write_ground_truth_markdown(output_dir, frames, edges, &pairs, &skipped)?;
    Ok(())
}

fn read_ground_truth_rows(path: &Path) -> AppResult<Vec<GroundTruthRow>> {
    let mut reader = csv::Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    let mut rows = Vec::new();
    for record in reader.records() {
        let record = record?;
        let a_label = required_field(&headers, &record, "a")?;
        let b_label = required_field(&headers, &record, "b")?;
        let x_offset_b_in_a = parse_required_f64(&headers, &record, "dx")?;
        let y_offset_b_in_a = parse_required_f64(&headers, &record, "dy")?;
        let relative_rotation_b_minus_a_degrees =
            parse_optional_f64(&headers, &record, "rotation_deg").unwrap_or(0.0);
        rows.push(GroundTruthRow {
            a_label,
            b_label,
            x_offset_b_in_a,
            y_offset_b_in_a,
            relative_rotation_b_minus_a_degrees,
            confidence: optional_field(&headers, &record, "confidence").unwrap_or_default(),
            cluster: optional_field(&headers, &record, "cluster").unwrap_or_default(),
            notes: optional_field(&headers, &record, "notes").unwrap_or_default(),
        });
    }
    Ok(rows)
}

fn write_ground_truth_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    pairs: &[GroundTruthPair],
) -> AppResult<()> {
    let evidence = frame_topology_evidence(frames);
    let topology_config = topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors_for(&evidence);
    let anchors_by_frame = topology_anchors_by_item(frames.len(), &anchor_descriptors);
    let edge_map = edge_map(edges);

    let mut writer = csv::Writer::from_path(output_dir.join("ground-truth-pairwise.csv"))?;
    writer.write_record([
        "manual_a_label",
        "manual_b_label",
        "a",
        "b",
        "confidence",
        "cluster",
        "expected_x_offset_b_in_a",
        "expected_y_offset_b_in_a",
        "expected_relative_rotation_b_minus_a_deg",
        "expected_a_to_b_angle_deg",
        "expected_a_to_b_tx",
        "expected_a_to_b_ty",
        "edge_present",
        "accepted",
        "base_accepted",
        "topology_anchor_confirmed",
        "estimated_a_to_b_angle_deg",
        "estimated_a_to_b_tx",
        "estimated_a_to_b_ty",
        "angle_error_deg",
        "translation_error_px",
        "inliers",
        "avg_hamming",
        "residual_rms",
        "orientation_rms_deg",
        "pair_distance_rms",
        "geometry_score",
        "topology_weighted_support",
        "topology_combined_weighted_support",
        "anchor_descriptor_matches",
        "anchor_descriptor_weighted_support",
        "notes",
    ])?;

    for pair in pairs {
        let a = pair.a.min(pair.b);
        let b = pair.a.max(pair.b);
        let expected = if pair.a == a {
            pair.expected_a_to_b
        } else {
            pair.expected_a_to_b.inverse()
        };
        let edge = edge_map.get(&(a, b)).copied();
        let stats = edge.map(|edge| {
            topology_hypothesis_stats(
                &evidence,
                &anchors_by_frame,
                edge.a,
                edge.b,
                edge.transform_ab,
                topology_config,
            )
        });
        let (angle_error, translation_error) = edge.map_or((f64::NAN, f64::NAN), |edge| {
            (
                signed_angle_error_degrees(
                    edge.transform_ab.angle.to_degrees(),
                    expected.angle.to_degrees(),
                )
                .abs(),
                ((edge.transform_ab.tx - expected.tx).powi(2)
                    + (edge.transform_ab.ty - expected.ty).powi(2))
                .sqrt(),
            )
        });
        writer.write_record([
            pair.a_label.clone(),
            pair.b_label.clone(),
            frame_name(a),
            frame_name(b),
            pair.confidence.clone(),
            pair.cluster.clone(),
            format!("{:.2}", pair.x_offset_b_in_a),
            format!("{:.2}", pair.y_offset_b_in_a),
            format!("{:.2}", pair.relative_rotation_b_minus_a_degrees),
            format!("{:.2}", expected.angle.to_degrees()),
            format!("{:.2}", expected.tx),
            format!("{:.2}", expected.ty),
            yes_no(edge.is_some()).to_owned(),
            edge.map_or(String::new(), |edge| yes_no(edge.accepted).to_owned()),
            edge.map_or(String::new(), |edge| yes_no(edge.base_accepted).to_owned()),
            edge.map_or(String::new(), |edge| {
                yes_no(edge.topology_anchor_confirmed).to_owned()
            }),
            edge.map_or(String::new(), |edge| {
                format!("{:.2}", edge.transform_ab.angle.to_degrees())
            }),
            edge.map_or(String::new(), |edge| format!("{:.2}", edge.transform_ab.tx)),
            edge.map_or(String::new(), |edge| format!("{:.2}", edge.transform_ab.ty)),
            finite_or_blank(angle_error),
            finite_or_blank(translation_error),
            edge.map_or(String::new(), |edge| edge.inliers.to_string()),
            edge.map_or(String::new(), |edge| format!("{:.2}", edge.average_hamming)),
            edge.map_or(String::new(), |edge| format!("{:.2}", edge.residual_rms)),
            edge.map_or(String::new(), |edge| {
                format!("{:.2}", edge.orientation_rms_degrees)
            }),
            edge.map_or(String::new(), |edge| {
                format!("{:.2}", edge.pair_distance_rms)
            }),
            edge.map_or(String::new(), |edge| format!("{:.2}", edge.geometry_score)),
            stats.as_ref().map_or(String::new(), |stats| {
                stats.topology_weighted_support.to_string()
            }),
            stats.as_ref().map_or(String::new(), |stats| {
                format!("{:.4}", stats.topology_combined_weighted_support)
            }),
            stats.as_ref().map_or(String::new(), |stats| {
                stats.anchor_descriptor_matches.to_string()
            }),
            stats.as_ref().map_or(String::new(), |stats| {
                format!("{:.4}", stats.anchor_descriptor_weighted_support)
            }),
            pair.notes.clone(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn write_ground_truth_markdown(
    output_dir: &Path,
    _frames: &[FrameInput],
    edges: &[MosaicEdge],
    pairs: &[GroundTruthPair],
    skipped: &[String],
) -> AppResult<()> {
    let edge_map = edge_map(edges);
    let mut accepted = 0;
    let mut missing_acceptance = Vec::new();
    let mut transform_errors = Vec::new();
    for pair in pairs {
        let a = pair.a.min(pair.b);
        let b = pair.a.max(pair.b);
        let expected = if pair.a == a {
            pair.expected_a_to_b
        } else {
            pair.expected_a_to_b.inverse()
        };
        if let Some(edge) = edge_map.get(&(a, b)) {
            if edge.accepted {
                accepted += 1;
            } else {
                missing_acceptance.push((pair, *edge));
            }
            transform_errors.push((
                pair,
                *edge,
                signed_angle_error_degrees(
                    edge.transform_ab.angle.to_degrees(),
                    expected.angle.to_degrees(),
                )
                .abs(),
                ((edge.transform_ab.tx - expected.tx).powi(2)
                    + (edge.transform_ab.ty - expected.ty).powi(2))
                .sqrt(),
            ));
        }
    }
    transform_errors.sort_by(|left, right| right.3.total_cmp(&left.3));
    missing_acceptance.sort_by(|left, right| {
        right
            .1
            .score
            .total_cmp(&left.1.score)
            .then_with(|| right.1.inliers.cmp(&left.1.inliers))
    });

    let mut report = String::new();
    report.push_str("# Ground-truth frame-stitch evaluation\n\n");
    report.push_str("Manual pair offsets are treated as evaluation labels only. They are not used for pair acceptance or placement.\n\n");
    report.push_str("Expected CSV schema: `a,b,dx,dy,rotation_deg,confidence,cluster,notes`. Only `a`, `b`, `dx`, and `dy` are required. `dx`/`dy` place frame B's origin in frame A's canonical 64x80 coordinate frame; `rotation_deg` is B minus A.\n\n");
    report.push_str(&format!("- manual pairs: {}\n", pairs.len()));
    report.push_str(&format!("- accepted manual pairs: {}\n", accepted));
    report.push_str(&format!(
        "- rejected manual pairs: {}\n",
        pairs.len().saturating_sub(accepted)
    ));
    report.push_str(&format!("- skipped CSV rows: {}\n\n", skipped.len()));
    report.push_str("Detailed rows are written to `ground-truth-pairwise.csv`.\n\n");

    report.push_str("## Rejected manual pairs with strongest stitch evidence\n\n");
    report
        .push_str("| pair | inliers | score | hamming | residual | geometry | angle | tx | ty |\n");
    report.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    if missing_acceptance.is_empty() {
        report.push_str("| _none_ | | | | | | | | |\n");
    } else {
        for (pair, edge) in missing_acceptance.iter().take(20) {
            report.push_str(&format!(
                "| {}↔{} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
                pair.a_label,
                pair.b_label,
                edge.inliers,
                edge.score,
                edge.average_hamming,
                edge.residual_rms,
                edge.geometry_score,
                edge.transform_ab.angle.to_degrees(),
                edge.transform_ab.tx,
                edge.transform_ab.ty,
            ));
        }
    }

    report.push_str("\n## Largest transform disagreements on manual pairs\n\n");
    report.push_str("| pair | accepted | angle error | translation error | estimated angle | estimated tx | estimated ty |\n");
    report.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n");
    if transform_errors.is_empty() {
        report.push_str("| _none_ | | | | | | |\n");
    } else {
        for (pair, edge, angle_error, translation_error) in transform_errors.iter().take(20) {
            report.push_str(&format!(
                "| {}↔{} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
                pair.a_label,
                pair.b_label,
                yes_no(edge.accepted),
                angle_error,
                translation_error,
                edge.transform_ab.angle.to_degrees(),
                edge.transform_ab.tx,
                edge.transform_ab.ty,
            ));
        }
    }

    if !skipped.is_empty() {
        report.push_str("\n## Skipped rows\n\n");
        for skipped_row in skipped {
            report.push_str(&format!("- {skipped_row}\n"));
        }
    }
    std::fs::write(output_dir.join("ground-truth-report.md"), report)?;
    Ok(())
}

fn edge_map(edges: &[MosaicEdge]) -> HashMap<(usize, usize), &MosaicEdge> {
    edges.iter().map(|edge| ((edge.a, edge.b), edge)).collect()
}

fn frame_aliases(frames: &[FrameInput]) -> HashMap<String, usize> {
    let mut aliases = HashMap::new();
    for (index, frame) in frames.iter().enumerate() {
        let ordinal = index + 1;
        for alias in [
            frame_name(index),
            format!("patch-{ordinal:03}"),
            format!("patch-{ordinal:03}.pgm"),
            format!("patch-{ordinal:03}.raw"),
            format!("patch-{ordinal}"),
            format!("patch-{ordinal}.pgm"),
            format!("patch-{ordinal}.raw"),
            format!("frame-{ordinal:03}"),
            format!("frame-{ordinal:03}.pgm"),
            format!("frame-{ordinal:03}.raw"),
            format!("frame-{ordinal}"),
            format!("frame-{ordinal}.pgm"),
            format!("frame-{ordinal}.raw"),
            format!("{ordinal:03}"),
            ordinal.to_string(),
        ] {
            aliases.insert(normalize_label(&alias), index);
        }
        if let Some(file_name) = frame.path.file_name().and_then(|value| value.to_str()) {
            aliases.insert(normalize_label(file_name), index);
        }
        if let Some(stem) = frame.path.file_stem().and_then(|value| value.to_str()) {
            aliases.insert(normalize_label(stem), index);
        }
    }
    aliases
}

fn expected_transform_from_manual_offset(
    x_offset_b_in_a: f64,
    y_offset_b_in_a: f64,
    relative_rotation_b_minus_a_degrees: f64,
) -> SimilarityTransform {
    let angle = -relative_rotation_b_minus_a_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    SimilarityTransform {
        angle,
        tx: -(x_offset_b_in_a * cosine - y_offset_b_in_a * sine),
        ty: -(x_offset_b_in_a * sine + y_offset_b_in_a * cosine),
    }
}

fn required_field(
    headers: &csv::StringRecord,
    record: &csv::StringRecord,
    name: &str,
) -> AppResult<String> {
    optional_field(headers, record, name)
        .ok_or_else(|| format!("ground truth CSV missing required column {name:?}").into())
}

fn optional_field(
    headers: &csv::StringRecord,
    record: &csv::StringRecord,
    name: &str,
) -> Option<String> {
    headers
        .iter()
        .position(|header| header == name)
        .and_then(|index| record.get(index))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn parse_required_f64(
    headers: &csv::StringRecord,
    record: &csv::StringRecord,
    name: &str,
) -> AppResult<f64> {
    let value = required_field(headers, record, name)?;
    value
        .parse()
        .map_err(|error| format!("invalid numeric ground truth value in {name:?}: {error}").into())
}

fn parse_optional_f64(
    headers: &csv::StringRecord,
    record: &csv::StringRecord,
    name: &str,
) -> Option<f64> {
    optional_field(headers, record, name).and_then(|value| value.parse().ok())
}

fn normalize_label(label: &str) -> String {
    label.trim().to_ascii_lowercase()
}

fn finite_or_blank(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.2}")
    } else {
        String::new()
    }
}

fn signed_angle_error_degrees(actual: f64, expected: f64) -> f64 {
    let mut delta = actual - expected;
    while delta <= -180.0 {
        delta += 360.0;
    }
    while delta > 180.0 {
        delta -= 360.0;
    }
    delta
}
