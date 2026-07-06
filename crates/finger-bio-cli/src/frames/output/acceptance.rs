use super::*;

pub(in crate::frames) fn write_frame_acceptance_diagnostics(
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
