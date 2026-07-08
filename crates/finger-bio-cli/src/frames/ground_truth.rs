use std::collections::HashMap;
use std::path::Path;

use finger_bio_core::{MosaicEdge, SimilarityTransform};

use super::{
    AppResult, ContactBlobSupportSummary, FrameInput, contact_blob_support_summary, frame_name,
    frame_topology_evidence, ridge_course_vectors, topology_promotion_config, yes_no,
};
use crate::topology_common::{topology_anchor_descriptors_for, topology_anchors_by_item};
use finger_bio_core::topology_hypothesis_stats;

const RIDGE_FLOW_MAX_POSITION_ERROR: f64 = 5.0;
const RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES: f64 = 25.0;
const GROUND_TRUTH_CLOSE_TRANSLATION_ERROR: f64 = 3.5;
const GROUND_TRUTH_CLOSE_ANGLE_ERROR_DEGREES: f64 = 3.0;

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

    let ridge_flow = write_ground_truth_ridge_flow_csv(output_dir, frames, &pairs)?;
    let contact_blobs = write_ground_truth_contact_blob_csv(output_dir, frames, &pairs)?;
    write_ground_truth_pairwise_csv(output_dir, frames, edges, &pairs)?;
    write_ground_truth_markdown(
        output_dir,
        frames,
        edges,
        &pairs,
        &skipped,
        &ridge_flow,
        &contact_blobs,
    )?;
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
    let contact_summaries = pairs
        .iter()
        .map(|pair| contact_blob_support_summary(frames, pair.a, pair.b, pair.expected_a_to_b))
        .collect::<Vec<_>>();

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
        "candidate_bifurcation_support",
        "candidate_bifurcation_weighted_support",
        "manual_contact_blob_matches",
        "manual_contact_blob_weighted_support",
        "manual_contact_blob_mean_anchor_error",
        "manual_contact_blob_mean_relative_error",
        "manual_contact_blob_mean_orientation_error_deg",
        "notes",
    ])?;

    for (pair_index, pair) in pairs.iter().enumerate() {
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
        let contact_summary = &contact_summaries[pair_index];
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
            stats.as_ref().map_or(String::new(), |stats| {
                stats.candidate_bifurcation_support.to_string()
            }),
            stats.as_ref().map_or(String::new(), |stats| {
                format!("{:.4}", stats.candidate_bifurcation_weighted_support)
            }),
            contact_summary.matches.to_string(),
            format!("{:.4}", contact_summary.weighted_support),
            finite_or_blank(contact_summary.mean_anchor_error),
            finite_or_blank(contact_summary.mean_relative_error),
            finite_or_blank(contact_summary.mean_orientation_error_degrees),
            pair.notes.clone(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn write_ground_truth_contact_blob_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    pairs: &[GroundTruthPair],
) -> AppResult<Vec<ContactBlobSupportSummary>> {
    let mut writer = csv::Writer::from_path(output_dir.join("ground-truth-contact-blobs.csv"))?;
    writer.write_record([
        "manual_a_label",
        "manual_b_label",
        "a",
        "b",
        "confidence",
        "cluster",
        "expected_a_to_b_angle_deg",
        "expected_a_to_b_tx",
        "expected_a_to_b_ty",
        "matches",
        "weighted_support",
        "mean_centroid_error_px",
        "mean_anchor_error_px",
        "mean_relative_vector_error_px",
        "mean_orientation_error_deg",
        "mean_area_ratio",
        "notes",
    ])?;
    let mut summaries = Vec::new();
    for pair in pairs {
        let summary = contact_blob_support_summary(frames, pair.a, pair.b, pair.expected_a_to_b);
        writer.write_record([
            pair.a_label.clone(),
            pair.b_label.clone(),
            frame_name(pair.a),
            frame_name(pair.b),
            pair.confidence.clone(),
            pair.cluster.clone(),
            format!("{:.2}", pair.expected_a_to_b.angle.to_degrees()),
            format!("{:.2}", pair.expected_a_to_b.tx),
            format!("{:.2}", pair.expected_a_to_b.ty),
            summary.matches.to_string(),
            format!("{:.4}", summary.weighted_support),
            finite_or_blank(summary.mean_centroid_error),
            finite_or_blank(summary.mean_anchor_error),
            finite_or_blank(summary.mean_relative_error),
            finite_or_blank(summary.mean_orientation_error_degrees),
            finite_or_blank(summary.mean_area_ratio),
            pair.notes.clone(),
        ])?;
        summaries.push(summary);
    }
    writer.flush()?;
    Ok(summaries)
}

#[derive(Clone, Debug)]
struct RidgeFlowSummary {
    pair_index: usize,
    a_vectors: usize,
    b_vectors: usize,
    matches: usize,
    match_ratio_a: f64,
    match_ratio_b: f64,
    weighted_support: f64,
    mean_position_error: f64,
    mean_angle_error_degrees: f64,
    mean_match_coherence: f64,
}

#[derive(Clone, Debug)]
struct RidgeFlowCandidate {
    score: f64,
    a_index: usize,
    b_index: usize,
    position_error: f64,
    angle_error: f64,
    coherence: f64,
}

#[derive(Clone, Debug, Default)]
struct GroundTruthEvaluationSummary {
    manual_pairs: usize,
    accepted_manual_pairs: usize,
    rejected_manual_pairs: usize,
    rejected_close_transform_pairs: usize,
    rejected_bad_transform_pairs: usize,
    accepted_edges_not_in_ground_truth: usize,
    base_accepted_manual_pairs: usize,
    topology_confirmed_manual_pairs: usize,
}

#[derive(Clone, Debug)]
struct GroundTruthPairEvaluation<'a> {
    pair: &'a GroundTruthPair,
    edge: &'a MosaicEdge,
    angle_error: f64,
    translation_error: f64,
}

fn write_ground_truth_ridge_flow_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    pairs: &[GroundTruthPair],
) -> AppResult<Vec<RidgeFlowSummary>> {
    let mut writer = csv::Writer::from_path(output_dir.join("ground-truth-ridge-flow.csv"))?;
    writer.write_record([
        "manual_a_label",
        "manual_b_label",
        "a",
        "b",
        "confidence",
        "cluster",
        "expected_a_to_b_angle_deg",
        "expected_a_to_b_tx",
        "expected_a_to_b_ty",
        "max_position_error_px",
        "max_angle_error_deg",
        "a_vectors",
        "b_vectors",
        "matches",
        "match_ratio_a",
        "match_ratio_b",
        "weighted_support",
        "mean_position_error_px",
        "mean_angle_error_deg",
        "mean_match_coherence",
        "notes",
    ])?;

    let vectors_by_frame = frames.iter().map(ridge_course_vectors).collect::<Vec<_>>();
    let mut summaries = Vec::new();
    for (pair_index, pair) in pairs.iter().enumerate() {
        let first = &vectors_by_frame[pair.a];
        let second = &vectors_by_frame[pair.b];
        let matches = ridge_flow_matches(first, second, pair.expected_a_to_b);
        let summary = summarize_ridge_flow(pair_index, first.len(), second.len(), &matches);
        writer.write_record([
            pair.a_label.clone(),
            pair.b_label.clone(),
            frame_name(pair.a),
            frame_name(pair.b),
            pair.confidence.clone(),
            pair.cluster.clone(),
            format!("{:.2}", pair.expected_a_to_b.angle.to_degrees()),
            format!("{:.2}", pair.expected_a_to_b.tx),
            format!("{:.2}", pair.expected_a_to_b.ty),
            format!("{RIDGE_FLOW_MAX_POSITION_ERROR:.2}"),
            format!("{RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES:.2}"),
            summary.a_vectors.to_string(),
            summary.b_vectors.to_string(),
            summary.matches.to_string(),
            format!("{:.4}", summary.match_ratio_a),
            format!("{:.4}", summary.match_ratio_b),
            format!("{:.4}", summary.weighted_support),
            finite_or_blank(summary.mean_position_error),
            finite_or_blank(summary.mean_angle_error_degrees),
            finite_or_blank(summary.mean_match_coherence),
            pair.notes.clone(),
        ])?;
        summaries.push(summary);
    }
    writer.flush()?;
    Ok(summaries)
}

fn ridge_flow_matches(
    first: &[super::RidgeCourseVector],
    second: &[super::RidgeCourseVector],
    transform: SimilarityTransform,
) -> Vec<RidgeFlowCandidate> {
    let max_angle_error = RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES.to_radians();
    let mut candidates = Vec::new();
    for (a_index, first_vector) in first.iter().enumerate() {
        let (predicted_x, predicted_y) = transform.transform_point(first_vector.x, first_vector.y);
        let predicted_angle =
            (first_vector.angle + transform.angle).rem_euclid(std::f64::consts::PI);
        for (b_index, second_vector) in second.iter().enumerate() {
            let position_error =
                (predicted_x - second_vector.x).hypot(predicted_y - second_vector.y);
            if position_error > RIDGE_FLOW_MAX_POSITION_ERROR {
                continue;
            }
            let angle_error = axial_angle_delta(predicted_angle, second_vector.angle);
            if angle_error > max_angle_error {
                continue;
            }
            let coherence =
                (first_vector.coherence.max(0.0) * second_vector.coherence.max(0.0)).sqrt();
            let normalized_position = position_error / RIDGE_FLOW_MAX_POSITION_ERROR;
            let normalized_angle = angle_error / max_angle_error;
            candidates.push(RidgeFlowCandidate {
                score: normalized_position + normalized_angle,
                a_index,
                b_index,
                position_error,
                angle_error,
                coherence,
            });
        }
    }
    candidates.sort_by(|left, right| left.score.total_cmp(&right.score));
    let mut used_first = vec![false; first.len()];
    let mut used_second = vec![false; second.len()];
    let mut matches = Vec::new();
    for candidate in candidates {
        if used_first[candidate.a_index] || used_second[candidate.b_index] {
            continue;
        }
        used_first[candidate.a_index] = true;
        used_second[candidate.b_index] = true;
        matches.push(candidate);
    }
    matches
}

fn summarize_ridge_flow(
    pair_index: usize,
    a_vectors: usize,
    b_vectors: usize,
    matches: &[RidgeFlowCandidate],
) -> RidgeFlowSummary {
    let match_count = matches.len();
    let max_angle_error = RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES.to_radians();
    let weighted_support = matches
        .iter()
        .map(|candidate| {
            let position_weight =
                (1.0 - candidate.position_error / RIDGE_FLOW_MAX_POSITION_ERROR).clamp(0.0, 1.0);
            let angle_weight = (1.0 - candidate.angle_error / max_angle_error).clamp(0.0, 1.0);
            position_weight * angle_weight * candidate.coherence
        })
        .sum();
    RidgeFlowSummary {
        pair_index,
        a_vectors,
        b_vectors,
        matches: match_count,
        match_ratio_a: ratio(match_count, a_vectors),
        match_ratio_b: ratio(match_count, b_vectors),
        weighted_support,
        mean_position_error: mean(matches.iter().map(|candidate| candidate.position_error)),
        mean_angle_error_degrees: mean(
            matches
                .iter()
                .map(|candidate| candidate.angle_error.to_degrees()),
        ),
        mean_match_coherence: mean(matches.iter().map(|candidate| candidate.coherence)),
    }
}

fn write_ground_truth_markdown(
    output_dir: &Path,
    _frames: &[FrameInput],
    edges: &[MosaicEdge],
    pairs: &[GroundTruthPair],
    skipped: &[String],
    ridge_flow: &[RidgeFlowSummary],
    contact_blobs: &[ContactBlobSupportSummary],
) -> AppResult<()> {
    let edge_map = edge_map(edges);
    let ground_truth_keys = pairs
        .iter()
        .map(|pair| unordered_pair_key(pair.a, pair.b))
        .collect::<std::collections::HashSet<_>>();
    let mut summary = GroundTruthEvaluationSummary {
        manual_pairs: pairs.len(),
        ..GroundTruthEvaluationSummary::default()
    };
    let mut missing_acceptance = Vec::new();
    let mut rejected_close_transform = Vec::new();
    let mut accepted_not_ground_truth = edges
        .iter()
        .filter(|edge| {
            edge.accepted && !ground_truth_keys.contains(&unordered_pair_key(edge.a, edge.b))
        })
        .collect::<Vec<_>>();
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
            let angle_error = signed_angle_error_degrees(
                edge.transform_ab.angle.to_degrees(),
                expected.angle.to_degrees(),
            )
            .abs();
            let translation_error = ((edge.transform_ab.tx - expected.tx).powi(2)
                + (edge.transform_ab.ty - expected.ty).powi(2))
            .sqrt();
            if edge.accepted {
                summary.accepted_manual_pairs += 1;
            } else {
                missing_acceptance.push((pair, *edge));
                if transform_is_close(angle_error, translation_error) {
                    summary.rejected_close_transform_pairs += 1;
                    rejected_close_transform.push(GroundTruthPairEvaluation {
                        pair,
                        edge,
                        angle_error,
                        translation_error,
                    });
                } else {
                    summary.rejected_bad_transform_pairs += 1;
                }
            }
            if edge.base_accepted {
                summary.base_accepted_manual_pairs += 1;
            }
            if edge.topology_anchor_confirmed {
                summary.topology_confirmed_manual_pairs += 1;
            }
            transform_errors.push((pair, *edge, angle_error, translation_error));
        }
    }
    summary.rejected_manual_pairs = summary
        .manual_pairs
        .saturating_sub(summary.accepted_manual_pairs);
    summary.accepted_edges_not_in_ground_truth = accepted_not_ground_truth.len();
    transform_errors.sort_by(|left, right| right.3.total_cmp(&left.3));
    missing_acceptance.sort_by(|left, right| {
        right
            .1
            .score
            .total_cmp(&left.1.score)
            .then_with(|| right.1.inliers.cmp(&left.1.inliers))
    });
    rejected_close_transform.sort_by(|left, right| {
        right
            .edge
            .score
            .total_cmp(&left.edge.score)
            .then_with(|| right.edge.inliers.cmp(&left.edge.inliers))
    });
    accepted_not_ground_truth.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| right.inliers.cmp(&left.inliers))
    });

    let mut report = String::new();
    report.push_str("# Ground-truth frame-stitch evaluation\n\n");
    report.push_str("Manual pair offsets are treated as evaluation labels only. They are not used for pair acceptance or placement.\n\n");
    report.push_str("Expected CSV schema: `a,b,dx,dy,rotation_deg,confidence,cluster,notes`. Only `a`, `b`, `dx`, and `dy` are required. `dx`/`dy` place frame B's origin in frame A's canonical 64x80 coordinate frame; `rotation_deg` is B minus A.\n\n");
    report.push_str(&format!("- manual pairs: {}\n", summary.manual_pairs));
    report.push_str(&format!(
        "- accepted manual pairs: {}\n",
        summary.accepted_manual_pairs
    ));
    report.push_str(&format!(
        "- rejected manual pairs: {}\n",
        summary.rejected_manual_pairs
    ));
    report.push_str(&format!("- skipped CSV rows: {}\n\n", skipped.len()));
    report.push_str("Detailed stitch rows are written to `ground-truth-pairwise.csv`; manual-transform ridge-course agreement is written to `ground-truth-ridge-flow.csv`; manual-transform contact-blob constellation support is written to `ground-truth-contact-blobs.csv`.\n\n");

    report.push_str("## Evaluation summary\n\n");
    report.push_str(&format!(
        "A rejected pair is counted as transform-close when the candidate transform is within {:.1}px translation error and {:.1}° angle error of the manual transform.\n\n",
        GROUND_TRUTH_CLOSE_TRANSLATION_ERROR, GROUND_TRUTH_CLOSE_ANGLE_ERROR_DEGREES
    ));
    report.push_str("| metric | count | rate |\n");
    report.push_str("| --- | ---: | ---: |\n");
    append_summary_row(
        &mut report,
        "ground-truth pairs",
        summary.manual_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "accepted ground-truth pairs",
        summary.accepted_manual_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "rejected ground-truth pairs",
        summary.rejected_manual_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "rejected but transform-close",
        summary.rejected_close_transform_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "rejected with poor/missing transform",
        summary.rejected_bad_transform_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "base-accepted ground-truth pairs",
        summary.base_accepted_manual_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "topology-confirmed ground-truth pairs",
        summary.topology_confirmed_manual_pairs,
        summary.manual_pairs,
    );
    append_summary_row(
        &mut report,
        "accepted edges not listed in ground truth",
        summary.accepted_edges_not_in_ground_truth,
        edges.iter().filter(|edge| edge.accepted).count(),
    );

    report.push_str("\n## Rejected manual pairs with close transforms\n\n");
    report.push_str("| pair | inliers | score | hamming | residual | geometry | angle error | translation error |\n");
    report.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    if rejected_close_transform.is_empty() {
        report.push_str("| _none_ | | | | | | | |\n");
    } else {
        for evaluation in rejected_close_transform.iter().take(20) {
            report.push_str(&format!(
                "| {}↔{} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
                evaluation.pair.a_label,
                evaluation.pair.b_label,
                evaluation.edge.inliers,
                evaluation.edge.score,
                evaluation.edge.average_hamming,
                evaluation.edge.residual_rms,
                evaluation.edge.geometry_score,
                evaluation.angle_error,
                evaluation.translation_error,
            ));
        }
    }

    report.push_str("\n## Accepted edges not listed in ground truth\n\n");
    report
        .push_str("| pair | inliers | score | hamming | residual | geometry | angle | tx | ty |\n");
    report.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    if accepted_not_ground_truth.is_empty() {
        report.push_str("| _none_ | | | | | | | | |\n");
    } else {
        for edge in accepted_not_ground_truth.iter().take(20) {
            report.push_str(&format!(
                "| {}↔{} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
                frame_name(edge.a),
                frame_name(edge.b),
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

    report.push_str("\n## Strongest ridge-flow agreement under manual transforms\n\n");
    report.push_str("| pair | matches | weighted support | match ratio A | match ratio B | mean position error | mean angle error |\n");
    report.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    if ridge_flow.is_empty() {
        report.push_str("| _none_ | | | | | | |\n");
    } else {
        let mut ranked = ridge_flow.iter().collect::<Vec<_>>();
        ranked.sort_by(|left, right| {
            right
                .weighted_support
                .total_cmp(&left.weighted_support)
                .then_with(|| right.matches.cmp(&left.matches))
        });
        for summary in ranked.into_iter().take(20) {
            let pair = &pairs[summary.pair_index];
            report.push_str(&format!(
                "| {}↔{} | {} | {:.4} | {:.3} | {:.3} | {} | {} |\n",
                pair.a_label,
                pair.b_label,
                summary.matches,
                summary.weighted_support,
                summary.match_ratio_a,
                summary.match_ratio_b,
                finite_or_blank(summary.mean_position_error),
                finite_or_blank(summary.mean_angle_error_degrees),
            ));
        }
    }

    report
        .push_str("\n## Strongest contact-blob constellation support under manual transforms\n\n");
    report.push_str("| pair | matches | weighted support | mean centroid error | mean anchor error | mean relative error | mean orientation error |\n");
    report.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    if contact_blobs.is_empty() {
        report.push_str("| _none_ | | | | | | |\n");
    } else {
        let mut ranked = contact_blobs.iter().enumerate().collect::<Vec<_>>();
        ranked.sort_by(|left, right| {
            right
                .1
                .weighted_support
                .total_cmp(&left.1.weighted_support)
                .then_with(|| right.1.matches.cmp(&left.1.matches))
        });
        for (pair_index, summary) in ranked.into_iter().take(20) {
            let pair = &pairs[pair_index];
            report.push_str(&format!(
                "| {}↔{} | {} | {:.4} | {} | {} | {} | {} |\n",
                pair.a_label,
                pair.b_label,
                summary.matches,
                summary.weighted_support,
                finite_or_blank(summary.mean_centroid_error),
                finite_or_blank(summary.mean_anchor_error),
                finite_or_blank(summary.mean_relative_error),
                finite_or_blank(summary.mean_orientation_error_degrees),
            ));
        }
    }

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

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn append_summary_row(report: &mut String, label: &str, count: usize, denominator: usize) {
    report.push_str(&format!(
        "| {label} | {count} | {:.3} |\n",
        ratio(count, denominator)
    ));
}

fn transform_is_close(angle_error_degrees: f64, translation_error: f64) -> bool {
    angle_error_degrees <= GROUND_TRUTH_CLOSE_ANGLE_ERROR_DEGREES
        && translation_error <= GROUND_TRUTH_CLOSE_TRANSLATION_ERROR
}

fn unordered_pair_key(first: usize, second: usize) -> (usize, usize) {
    if first <= second {
        (first, second)
    } else {
        (second, first)
    }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0;
    let mut count = 0;
    for value in values {
        total += value;
        count += 1;
    }
    if count == 0 {
        f64::NAN
    } else {
        total / count as f64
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

fn axial_angle_delta(first: f64, second: f64) -> f64 {
    let mut delta = (first - second).rem_euclid(std::f64::consts::PI);
    if delta > std::f64::consts::FRAC_PI_2 {
        delta = std::f64::consts::PI - delta;
    }
    delta.abs()
}
