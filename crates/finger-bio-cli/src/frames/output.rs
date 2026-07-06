use super::*;

mod pairwise;
mod reports;
mod topology_csv;

pub(super) use pairwise::*;
pub(super) use reports::*;
pub(super) use topology_csv::*;

pub(super) fn write_frame_expansion_diagnostics(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let config = EdgeAcceptanceConfig::default();
    let (components, ids) = frame_component_map(frames.len(), edges);
    let mut csv = String::from(
        "component_id,component_members,target_patch,total_predictions,best_cluster_size,best_cluster_score,best_cluster_mean_x,best_cluster_mean_y,best_cluster_mean_angle_deg,cluster_failures,support_edges\n",
    );
    let mut text = vec![
        "FT9201 frame-stitch expansion diagnostics".to_owned(),
        String::new(),
        "For each accepted component, this report shows which outside frames are being".to_owned(),
        "predicted by crossing edges, and how tightly those predicted poses cluster.".to_owned(),
        String::new(),
    ];

    for (component_index, component) in components.iter().enumerate() {
        if component.len() < 2 {
            continue;
        }
        let component_id = component_index + 1;
        let members = component
            .iter()
            .map(|index| frame_name(*index))
            .collect::<Vec<_>>();
        text.push(format!("component {}: {}", component_id, members.join(" ")));
        let mut grouped: Vec<(usize, Vec<ExpansionPrediction>)> = Vec::new();
        for outside in 0..frames.len() {
            if ids[outside] == component_id {
                continue;
            }
            let mut predictions = Vec::new();
            for (edge_index, edge) in edges.iter().enumerate() {
                let a_inside = ids[edge.a] == component_id;
                let b_inside = ids[edge.b] == component_id;
                if a_inside == b_inside {
                    continue;
                }
                let known = if a_inside { edge.a } else { edge.b };
                let target = if a_inside { edge.b } else { edge.a };
                if target != outside {
                    continue;
                }
                if let Some(known_pose) = poses[known]
                    && let Some(prediction_pose) = predicted_outside_pose(edge, known, known_pose)
                {
                    predictions.push(ExpansionPrediction {
                        edge_index,
                        known,
                        outside,
                        pose: prediction_pose,
                    });
                }
            }
            if !predictions.is_empty() {
                grouped.push((outside, predictions));
            }
        }
        grouped.sort_by(|left, right| {
            let left_cluster = best_prediction_cluster(&left.1, config);
            let right_cluster = best_prediction_cluster(&right.1, config);
            right_cluster.len().cmp(&left_cluster.len()).then_with(|| {
                cluster_score(&right_cluster, edges).total_cmp(&cluster_score(&left_cluster, edges))
            })
        });

        for (outside, predictions) in grouped {
            let best_cluster = best_prediction_cluster(&predictions, config);
            let cluster_pose = mean_prediction_pose(&best_cluster);
            let support_edges = best_cluster
                .iter()
                .map(|prediction| {
                    let edge = &edges[prediction.edge_index];
                    format!(
                        "{}:{}->{} inliers={} corr={:.4} hamming={:.2} overlap={:.3} accepted={} relaxed={} fail={}",
                        prediction.edge_index,
                        frame_name(prediction.known),
                        frame_name(prediction.outside),
                        edge.inliers,
                        edge.overlap_correlation,
                        edge.average_hamming,
                        edge.overlap_ratio,
                        yes_no(edge.accepted),
                        yes_no(edge.relaxed_accepted),
                        edge_failure_reasons(edge, config),
                    )
                })
                .collect::<Vec<_>>();
            let score = cluster_score(&best_cluster, edges);
            let cluster_failures = cluster_failure_reasons(&best_cluster, edges, config);
            csv.push_str(&format!(
                "{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{},{}\n",
                component_id,
                csv_escape(&members.join(" ")),
                frame_name(outside),
                predictions.len(),
                best_cluster.len(),
                score,
                cluster_pose.tx,
                cluster_pose.ty,
                cluster_pose.angle.to_degrees(),
                csv_escape(&cluster_failures),
                csv_escape(&support_edges.join(" | ")),
            ));
            text.push(format!(
                "  target {}: predictions={} best_cluster={} score={:.2} mean_pose=({:.2},{:.2},{:.2}deg) fail={}",
                frame_name(outside),
                predictions.len(),
                best_cluster.len(),
                score,
                cluster_pose.tx,
                cluster_pose.ty,
                cluster_pose.angle.to_degrees(),
                cluster_failures,
            ));
            for prediction in best_cluster {
                let edge = &edges[prediction.edge_index];
                text.push(format!(
                    "    via {} edge[{}]: inliers={} corr={:.4} hamming={:.2} overlap={:.3} tx={:+.2} ty={:+.2} angle={:+.2} fail={}",
                    frame_name(prediction.known),
                    prediction.edge_index,
                    edge.inliers,
                    edge.overlap_correlation,
                    edge.average_hamming,
                    edge.overlap_ratio,
                    prediction.pose.tx,
                    prediction.pose.ty,
                    prediction.pose.angle.to_degrees(),
                    edge_failure_reasons(edge, config),
                ));
            }
        }
        text.push(String::new());
    }

    fs::write(output_dir.join("expansion-diagnostics.csv"), csv)?;
    fs::write(
        output_dir.join("expansion-diagnostics.txt"),
        text.join("\n") + "\n",
    )?;
    Ok(())
}

pub(super) fn write_frame_acceptance_diagnostics(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    measurement: &EdgeMeasurementConfig,
    acceptance: EdgeAcceptanceConfig,
) -> AppResult<()> {
    let mut diagnostics = vec![
        "FT9201 Frame Stitching Diagnostics".to_owned(),
        "=".repeat(50),
        String::new(),
        "MEASUREMENT THRESHOLDS".to_owned(),
        format!("  min_inliers: {}", measurement.min_inliers),
        format!("  min_correlation: {:.3}", measurement.min_correlation),
        format!("  min_geometry: {:.1}", measurement.min_geometry),
        format!("  min_neighbor: {:.2}", measurement.min_neighbor),
        format!("  min_spread: {:.1}", measurement.min_spread),
        format!("  ransac_error: {:.1}", measurement.ransac_error),
        format!(
            "  max_orientation_rms_degrees: {:.2}",
            measurement.max_orientation_rms_degrees
        ),
        format!(
            "  max_pair_distance_rms: {:.2}",
            measurement.max_pair_distance_rms
        ),
        format!(
            "  corroboration_max_orientation_rms_degrees: {:.2}",
            measurement.corroboration_max_orientation_rms_degrees
        ),
        format!(
            "  corroboration_max_pair_distance_rms: {:.2}",
            measurement.corroboration_max_pair_distance_rms
        ),
        String::new(),
        "ACCEPTANCE THRESHOLDS".to_owned(),
        format!("  base_min_inliers: {}", acceptance.base_min_inliers),
        format!(
            "  base_min_correlation: {:.3}",
            acceptance.base_min_correlation
        ),
        format!(
            "  promote_min_correlation: {:.3}",
            acceptance.promote_min_correlation
        ),
        format!(
            "  expand_min_correlation: {:.3}",
            acceptance.expand_min_correlation
        ),
        String::new(),
        "FRAME FEATURE STATISTICS".to_owned(),
    ];

    for (idx, frame) in frames.iter().enumerate() {
        let features_refs: Vec<_> = frame.features.iter().collect();
        diagnostics.push(format!(
            "  {} features: {}, cells_4x5: {}/20, spread: {:.1}, foreground: {:.2}%",
            frame_name(idx),
            frame.features.len(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5),
            feature_spread(&features_refs),
            frame.foreground_coverage * 100.0
        ));
    }

    diagnostics.push(String::new());
    diagnostics.push("EDGE EVALUATION SUMMARY".to_owned());
    diagnostics.push(format!(
        "  Total edges: {}, Base accepted: {}, Accepted: {}, Provisional: {}",
        edges.len(),
        edges.iter().filter(|e| e.base_accepted).count(),
        edges.iter().filter(|e| e.accepted).count(),
        edges.iter().filter(|e| e.provisional).count()
    ));
    diagnostics.push(String::new());
    diagnostics.push("EDGE DETAILS (sorted by score)".to_owned());
    diagnostics.push("---".repeat(40));

    let mut sorted_edges = edges.iter().collect::<Vec<_>>();
    sorted_edges.sort_by(|a, b| b.score.total_cmp(&a.score));

    for (rank, edge) in sorted_edges.iter().enumerate() {
        let status = match (edge.accepted, edge.provisional, edge.expanded) {
            (true, _, _) => "ACCEPTED",
            (_, true, _) => "PROVISIONAL",
            (_, _, true) => "EXPANDED",
            _ => "REJECTED",
        };

        diagnostics.push(String::new());
        diagnostics.push(format!(
            "{:3}. {} vs {} | score: {:.2} | status: {}",
            rank + 1,
            frame_name(edge.a),
            frame_name(edge.b),
            edge.score,
            status
        ));
        diagnostics.push(format!(
            "     inliers: {} | hamming: {:.2} | spectral: {:.4} | residual: {:.2}",
            edge.inliers, edge.average_hamming, edge.average_spectral, edge.residual_rms
        ));
        diagnostics.push(format!(
            "     spread: {:.2} | geometry: {:.2} | neighbor: {:.3} | overlap_ratio: {:.3}",
            edge.inlier_spread, edge.geometry_score, edge.neighbor_consistency, edge.overlap_ratio
        ));
        diagnostics.push(format!(
            "     corr: {:.4} | pixels: {} | transform: ({:+.2}, {:+.2}) @ {:.1}°",
            edge.overlap_correlation,
            edge.overlap_pixels,
            edge.transform_ab.tx,
            edge.transform_ab.ty,
            edge.transform_ab.angle.to_degrees()
        ));

        if !edge.accepted {
            let mut violations = Vec::new();
            if edge.inliers < acceptance.base_min_inliers {
                violations.push(format!(
                    "base_inliers: {} < {}",
                    edge.inliers, acceptance.base_min_inliers
                ));
            }
            if edge.evidence_kind == EdgeEvidenceKind::ImageAssisted
                && edge.overlap_correlation < acceptance.base_min_correlation
                && !edge.relaxed_accepted
            {
                violations.push(format!(
                    "base_corr: {:.4} < {:.3}",
                    edge.overlap_correlation, acceptance.base_min_correlation
                ));
            }
            if edge.geometry_score < acceptance.min_geometry {
                violations.push(format!(
                    "geometry: {:.2} < {:.1}",
                    edge.geometry_score, acceptance.min_geometry
                ));
            }
            if edge.neighbor_consistency < acceptance.min_neighbor {
                violations.push(format!(
                    "neighbor: {:.3} < {:.2}",
                    edge.neighbor_consistency, acceptance.min_neighbor
                ));
            }

            if violations.is_empty() {
                diagnostics.push(
                    "     REASON: Other (graph structure, cycle, or expansion logic)".to_owned(),
                );
            } else {
                diagnostics.push(format!("     VIOLATIONS: {}", violations.join(" | ")));
            }
        }
    }

    diagnostics.push(String::new());
    diagnostics.push("CONNECTIVITY ANALYSIS".to_owned());
    diagnostics.push("---".repeat(40));

    for idx in 0..frames.len() {
        let connections: Vec<_> = edges
            .iter()
            .filter(|e| (e.a == idx || e.b == idx) && e.accepted)
            .map(|e| if e.a == idx { e.b } else { e.a })
            .collect();
        if connections.is_empty() {
            diagnostics.push(format!(
                "  {} has NO accepted connections (isolated)",
                frame_name(idx)
            ));
        } else {
            diagnostics.push(format!(
                "  {} connects to: {}",
                frame_name(idx),
                connections
                    .iter()
                    .map(|c| frame_name(*c))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    fs::write(
        output_dir.join("frame-stitch-diagnostics.txt"),
        diagnostics.join("\n"),
    )?;
    Ok(())
}
