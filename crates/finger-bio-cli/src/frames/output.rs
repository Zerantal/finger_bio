use super::*;

mod acceptance;
mod pairwise;
mod reports;
mod topology_csv;

pub(super) use acceptance::*;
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
