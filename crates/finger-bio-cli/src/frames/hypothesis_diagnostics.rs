use std::f64::consts::PI;

use super::*;

pub(super) fn write_frame_hypothesis_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    matching: MatchConfig,
    measurement: EdgeMeasurementConfig,
) -> AppResult<()> {
    let config = frame_topology_promotion_config();
    let anchor_descriptors = frame_topology_anchor_descriptors(frames);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut hypotheses_csv = String::from(
        "a,b,edge_accepted,topology_anchor_confirmed,hypothesis_rank,inliers,avg_hamming,residual_rms,orientation_rms_deg,pair_distance_rms,quality,angle_deg,tx,ty,topology_support,topology_weighted_support,topology_combined_weighted_support,ending_support,bifurcation_support,gap_support,ordinary_endpoint_support,border_endpoint_matches,uncertain_endpoint_matches,mean_topology_error,mean_endpoint_position_error,mean_endpoint_direction_error_deg,anchor_descriptor_matches,anchor_descriptor_weighted_support,mean_anchor_descriptor_position_error,mean_anchor_descriptor_direction_error_deg,mean_anchor_descriptor_distance_deg,soft_anchor_support,soft_geometry_support,soft_continuation_support,soft_junction_support,soft_weighted_support,mean_soft_position_error,mean_soft_direction_error_deg\n",
    );
    let mut inliers_csv = String::from(
        "a,b,hypothesis_rank,match_index,feature_a,feature_b,descriptor_distance,ax,ay,bx,by,predicted_bx,predicted_by,residual\n",
    );
    let mut soft_matches_csv = String::from(
        "a,b,hypothesis_rank,match_index,kind,event_a,event_b,geometry_consistent,position_error,direction_error_deg,length_error,score\n",
    );
    let mut endpoint_matches_csv = String::from(
        "a,b,hypothesis_rank,match_index,class,endpoint_a,endpoint_b,hard_support,position_error,direction_error_deg,score\n",
    );
    let mut anchor_matches_csv = String::from(
        "a,b,hypothesis_rank,match_index,kind,anchor_a,anchor_b,position_error,direction_error_deg,descriptor_distance_deg,shared_cells,score\n",
    );
    for edge in ordered {
        let tentative =
            match_features(&frames[edge.a].features, &frames[edge.b].features, matching);
        let ransac = ransac_similarity(
            &frames[edge.a].features,
            &frames[edge.b].features,
            &tentative,
            measurement.ransac_error,
        );
        for (rank, hypothesis) in ransac.hypotheses.iter().enumerate() {
            let hard_support = topology_transform_support(
                &frames[edge.a].topology,
                &frames[edge.b].topology,
                hypothesis.transform,
                5.0,
            );
            let soft_support = soft_topology_transform_support(
                &frames[edge.a].topology_soft,
                &frames[edge.b].topology_soft,
                hypothesis.transform,
                6.0,
            );
            let endpoint_support = endpoint_topology_transform_support(
                &frames[edge.a].topology_endpoints,
                &frames[edge.b].topology_endpoints,
                hypothesis.transform,
                5.0,
                35.0_f64.to_radians(),
            );
            let anchor_support = topology_anchor_transform_support(
                &anchors_by_frame[edge.a],
                &anchors_by_frame[edge.b],
                hypothesis.transform,
                6.0,
                45.0_f64.to_radians(),
                35.0_f64.to_radians(),
            );
            let topology_weighted = topology_weighted_support(
                hard_support.ending,
                hard_support.bifurcation,
                hard_support.gap,
                endpoint_support.ordinary_support,
            );
            let combined_weighted = topology_combined_weighted_support(
                topology_weighted,
                anchor_support.weighted_support,
                config,
            );
            hypotheses_csv.push_str(&format!(
                "{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.4},{},{},{},{},{},{},{:.2},{:.2},{:.2},{},{:.4},{:.2},{:.2},{:.2},{},{},{},{},{:.4},{:.2},{:.2}\n",
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted),
                yes_no(edge.topology_anchor_confirmed),
                rank + 1,
                hypothesis.inliers.len(),
                average_hamming_distance(
                    &frames[edge.a].features,
                    &frames[edge.b].features,
                    &hypothesis.inliers,
                ),
                hypothesis.residual_rms,
                hypothesis.orientation_rms_degrees,
                hypothesis.pair_distance_rms,
                hypothesis.quality,
                hypothesis.transform.angle.to_degrees(),
                hypothesis.transform.tx,
                hypothesis.transform.ty,
                hard_support.ending
                    + hard_support.bifurcation
                    + hard_support.gap
                    + endpoint_support.ordinary_support,
                topology_weighted,
                combined_weighted,
                hard_support.ending,
                hard_support.bifurcation,
                hard_support.gap,
                endpoint_support.ordinary_support,
                endpoint_support.border_matches,
                endpoint_support.uncertain_matches,
                hard_support.mean_position_error,
                endpoint_support.mean_position_error,
                endpoint_support.mean_direction_error_degrees,
                anchor_support.matches.len(),
                anchor_support.weighted_support,
                anchor_support.mean_position_error,
                anchor_support.mean_direction_error_degrees,
                anchor_support.mean_descriptor_distance_degrees,
                soft_support.anchor_support,
                soft_support.geometry_support,
                soft_support.continuation_support,
                soft_support.junction_support,
                soft_support.weighted_support,
                soft_support.mean_position_error,
                soft_support.mean_direction_error_degrees,
            ));
            for (match_index, soft_match) in soft_support.matches.iter().enumerate() {
                soft_matches_csv.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.5}\n",
                    frame_name(edge.a),
                    frame_name(edge.b),
                    rank + 1,
                    match_index,
                    soft_topology_kind_name(frames[edge.a].topology_soft[soft_match.first].kind),
                    soft_match.first,
                    soft_match.second,
                    yes_no(soft_match.geometry_consistent),
                    soft_match.position_error,
                    soft_match.direction_error_degrees,
                    soft_match.length_error,
                    soft_match.score,
                ));
            }
            for (match_index, endpoint_match) in endpoint_support.matches.iter().enumerate() {
                endpoint_matches_csv.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{:.2},{:.2},{:.5}\n",
                    frame_name(edge.a),
                    frame_name(edge.b),
                    rank + 1,
                    match_index,
                    endpoint_class_name(endpoint_match.class),
                    endpoint_match.first,
                    endpoint_match.second,
                    yes_no(endpoint_match.hard_support),
                    endpoint_match.position_error,
                    endpoint_match.direction_error_degrees,
                    endpoint_match.score,
                ));
            }
            for (match_index, anchor_match) in anchor_support.matches.iter().enumerate() {
                let anchor_a = &anchors_by_frame[edge.a][anchor_match.first];
                let anchor_b = &anchors_by_frame[edge.b][anchor_match.second];
                anchor_matches_csv.push_str(&format!(
                    "{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{},{:.5}\n",
                    frame_name(edge.a),
                    frame_name(edge.b),
                    rank + 1,
                    match_index,
                    topology_anchor_kind_name(anchor_a.kind),
                    anchor_a.anchor_index,
                    anchor_b.anchor_index,
                    anchor_match.position_error,
                    anchor_match.direction_error_degrees,
                    anchor_match.descriptor_distance_degrees,
                    anchor_match.shared_cells,
                    anchor_match.score,
                ));
            }
            append_hypothesis_inliers(
                &mut inliers_csv,
                edge.a,
                edge.b,
                rank + 1,
                &frames[edge.a].features,
                &frames[edge.b].features,
                hypothesis,
            );
        }
    }
    fs::write(output_dir.join("hypothesis-pairwise.csv"), hypotheses_csv)?;
    fs::write(output_dir.join("hypothesis-inliers.csv"), inliers_csv)?;
    fs::write(
        output_dir.join("hypothesis-soft-matches.csv"),
        soft_matches_csv,
    )?;
    fs::write(
        output_dir.join("hypothesis-endpoint-matches.csv"),
        endpoint_matches_csv,
    )?;
    fs::write(
        output_dir.join("hypothesis-anchor-descriptor-matches.csv"),
        anchor_matches_csv,
    )?;
    Ok(())
}

pub(super) fn write_frame_topology_hypothesis_summary_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    matching: MatchConfig,
    measurement: EdgeMeasurementConfig,
) -> AppResult<()> {
    let evidence = frame_topology_evidence(frames);
    let config = frame_topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors(&evidence, config);
    let anchors_by_frame = topology_anchors_by_patch(frames.len(), &anchor_descriptors);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut csv = String::from(
        "a,b,edge_accepted,topology_anchor_confirmed,accepted_rank,accepted_combined_score,accepted_hard_weighted,accepted_anchor_matches,accepted_anchor_weighted,accepted_angle_deg,accepted_tx,accepted_ty,best_combined_rank,best_combined_score,combined_score_delta,best_combined_inliers,best_combined_avg_hamming,best_combined_residual_rms,best_combined_orientation_rms_deg,best_combined_pair_distance_rms,best_combined_angle_deg,best_combined_tx,best_combined_ty,best_combined_hard_weighted,best_combined_anchor_matches,best_combined_anchor_weighted,best_combined_topology_support,best_combined_ending_support,best_combined_bifurcation_support,best_combined_gap_support,best_combined_ordinary_endpoint_support\n",
    );
    for edge in ordered {
        let tentative =
            match_features(&frames[edge.a].features, &frames[edge.b].features, matching);
        let ransac = ransac_similarity(
            &frames[edge.a].features,
            &frames[edge.b].features,
            &tentative,
            measurement.ransac_error,
        );
        let accepted_stats = topology_hypothesis_stats(
            &evidence,
            &anchors_by_frame,
            edge.a,
            edge.b,
            edge.transform_ab,
            config,
        );
        let accepted_rank = ransac
            .hypotheses
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| {
                transform_similarity_error(edge.transform_ab, left.transform).total_cmp(
                    &transform_similarity_error(edge.transform_ab, right.transform),
                )
            })
            .map_or(0, |(rank, _)| rank + 1);
        let best = ransac
            .hypotheses
            .iter()
            .enumerate()
            .map(|(rank, hypothesis)| {
                let stats = topology_hypothesis_stats(
                    &evidence,
                    &anchors_by_frame,
                    edge.a,
                    edge.b,
                    hypothesis.transform,
                    config,
                );
                (rank + 1, hypothesis, stats)
            })
            .max_by(|left, right| {
                left.2
                    .topology_combined_weighted_support
                    .total_cmp(&right.2.topology_combined_weighted_support)
                    .then_with(|| left.1.inliers.len().cmp(&right.1.inliers.len()))
                    .then_with(|| left.1.quality.total_cmp(&right.1.quality))
            });
        if let Some((best_rank, best_hypothesis, best_stats)) = best {
            let best_avg_hamming = average_hamming_distance(
                &frames[edge.a].features,
                &frames[edge.b].features,
                &best_hypothesis.inliers,
            );
            csv.push_str(&format!(
                "{},{},{},{},{},{:.4},{},{},{:.4},{:.2},{:.2},{:.2},{},{:.4},{:.4},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.4},{},{},{},{},{}\n",
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted),
                yes_no(edge.topology_anchor_confirmed),
                accepted_rank,
                accepted_stats.topology_combined_weighted_support,
                accepted_stats.topology_weighted_support,
                accepted_stats.anchor_descriptor_matches,
                accepted_stats.anchor_descriptor_weighted_support,
                edge.transform_ab.angle.to_degrees(),
                edge.transform_ab.tx,
                edge.transform_ab.ty,
                best_rank,
                best_stats.topology_combined_weighted_support,
                best_stats.topology_combined_weighted_support
                    - accepted_stats.topology_combined_weighted_support,
                best_hypothesis.inliers.len(),
                best_avg_hamming,
                best_hypothesis.residual_rms,
                best_hypothesis.orientation_rms_degrees,
                best_hypothesis.pair_distance_rms,
                best_hypothesis.transform.angle.to_degrees(),
                best_hypothesis.transform.tx,
                best_hypothesis.transform.ty,
                best_stats.topology_weighted_support,
                best_stats.anchor_descriptor_matches,
                best_stats.anchor_descriptor_weighted_support,
                best_stats.topology_support,
                best_stats.ending_support,
                best_stats.bifurcation_support,
                best_stats.gap_support,
                best_stats.ordinary_endpoint_support,
            ));
        } else {
            csv.push_str(&format!(
                "{},{},{},{},{},{:.4},{},{},{:.4},{:.2},{:.2},{:.2},0,0.0000,{:.4},0,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0,0,0.0000,0,0,0,0,0\n",
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted),
                yes_no(edge.topology_anchor_confirmed),
                accepted_rank,
                accepted_stats.topology_combined_weighted_support,
                accepted_stats.topology_weighted_support,
                accepted_stats.anchor_descriptor_matches,
                accepted_stats.anchor_descriptor_weighted_support,
                edge.transform_ab.angle.to_degrees(),
                edge.transform_ab.tx,
                edge.transform_ab.ty,
                -accepted_stats.topology_combined_weighted_support,
            ));
        }
    }
    fs::write(output_dir.join("topology-hypothesis-summary.csv"), csv)?;
    Ok(())
}

fn transform_similarity_error(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    let angle_error = axial_angle_delta(first.angle, second.angle)
        .to_degrees()
        .abs();
    let translation_error = (first.tx - second.tx).hypot(first.ty - second.ty);
    angle_error + translation_error
}

#[derive(Clone, Debug, Default)]
pub(super) struct SoftTopologySupport {
    pub(super) anchor_support: usize,
    pub(super) geometry_support: usize,
    pub(super) continuation_support: usize,
    pub(super) junction_support: usize,
    pub(super) weighted_support: f64,
    pub(super) mean_position_error: f64,
    pub(super) mean_direction_error_degrees: f64,
    pub(super) matches: Vec<SoftTopologyMatch>,
}

#[derive(Clone, Debug)]
pub(super) struct SoftTopologyMatch {
    pub(super) first: usize,
    pub(super) second: usize,
    pub(super) position_error: f64,
    pub(super) direction_error_degrees: f64,
    pub(super) length_error: f64,
    pub(super) score: f64,
    pub(super) geometry_consistent: bool,
}

pub(super) fn soft_topology_transform_support(
    first: &[SoftTopologyEvent],
    second: &[SoftTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> SoftTopologySupport {
    let mut candidates = Vec::new();
    for (first_index, event) in first.iter().enumerate() {
        let (anchor_x, anchor_y) = soft_topology_anchor(event);
        let (predicted_x, predicted_y) = transform.transform_point(anchor_x, anchor_y);
        for (second_index, other) in second.iter().enumerate() {
            if event.kind != other.kind || event.directions.len() != other.directions.len() {
                continue;
            }
            if event.kind == SoftTopologyKind::BranchAnomaly {
                continue;
            }
            let (other_x, other_y) = soft_topology_anchor(other);
            let position_error = (predicted_x - other_x).hypot(predicted_y - other_y);
            if position_error > max_position_error {
                continue;
            }
            let length_error = (event.length - other.length).abs();
            let length_tolerance = 4.0_f64.max(event.length.max(other.length) * 0.4);
            if event.kind == SoftTopologyKind::Continuation && length_error > length_tolerance {
                continue;
            }
            let direction_error =
                soft_direction_set_error(&event.directions, &other.directions, transform.angle);
            let geometry_limit = match event.kind {
                SoftTopologyKind::Continuation => 30.0_f64.to_radians(),
                SoftTopologyKind::Junction => 40.0_f64.to_radians(),
                SoftTopologyKind::BranchAnomaly => 0.0,
            };
            let confidence = (event.confidence.max(0.0) * other.confidence.max(0.0)).sqrt();
            let uncertainty = (event.uncertainty_fraction * other.uncertainty_fraction).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let length_score = if event.kind == SoftTopologyKind::Continuation {
                (1.0 - length_error / length_tolerance).max(0.0)
            } else {
                1.0
            };
            let direction_score = (1.0 - direction_error / 60.0_f64.to_radians()).max(0.0);
            let score = confidence
                * uncertainty
                * position_score
                * (0.5 + 0.5 * length_score)
                * (0.25 + 0.75 * direction_score);
            candidates.push(SoftTopologyMatch {
                first: first_index,
                second: second_index,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                length_error,
                score,
                geometry_consistent: direction_error <= geometry_limit,
            });
        }
    }
    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.position_error.total_cmp(&right.position_error))
    });
    let mut used_first = vec![false; first.len()];
    let mut used_second = vec![false; second.len()];
    let mut retained = Vec::new();
    for candidate in candidates {
        if used_first[candidate.first] || used_second[candidate.second] {
            continue;
        }
        used_first[candidate.first] = true;
        used_second[candidate.second] = true;
        retained.push(candidate);
    }
    let mut support = SoftTopologySupport {
        anchor_support: retained.len(),
        geometry_support: retained
            .iter()
            .filter(|candidate| candidate.geometry_consistent)
            .count(),
        weighted_support: retained.iter().map(|candidate| candidate.score).sum(),
        mean_position_error: retained
            .iter()
            .map(|candidate| candidate.position_error)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        mean_direction_error_degrees: retained
            .iter()
            .map(|candidate| candidate.direction_error_degrees)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        matches: retained,
        ..SoftTopologySupport::default()
    };
    for candidate in &support.matches {
        match first[candidate.first].kind {
            SoftTopologyKind::Continuation => support.continuation_support += 1,
            SoftTopologyKind::Junction => support.junction_support += 1,
            SoftTopologyKind::BranchAnomaly => {}
        }
    }
    support
}

fn soft_topology_anchor(event: &SoftTopologyEvent) -> (f64, f64) {
    match (event.other_x, event.other_y) {
        (Some(other_x), Some(other_y)) if event.kind == SoftTopologyKind::Continuation => {
            ((event.x + other_x) * 0.5, (event.y + other_y) * 0.5)
        }
        _ => (event.x, event.y),
    }
}

fn soft_direction_set_error(first: &[f64], second: &[f64], transform_angle: f64) -> f64 {
    if first.len() != second.len() || first.is_empty() {
        return PI;
    }
    let transformed = first
        .iter()
        .map(|direction| direction + transform_angle)
        .collect::<Vec<_>>();
    let mut used = vec![false; second.len()];
    soft_direction_assignment_error(&transformed, second, &mut used, 0, 0.0).sqrt()
        / (first.len() as f64).sqrt()
}

fn soft_direction_assignment_error(
    first: &[f64],
    second: &[f64],
    used: &mut [bool],
    index: usize,
    squared_error: f64,
) -> f64 {
    if index == first.len() {
        return squared_error;
    }
    let mut best = f64::INFINITY;
    for candidate in 0..second.len() {
        if used[candidate] {
            continue;
        }
        used[candidate] = true;
        let error = circular_direction_error(first[index], second[candidate]);
        best = best.min(soft_direction_assignment_error(
            first,
            second,
            used,
            index + 1,
            squared_error + error * error,
        ));
        used[candidate] = false;
    }
    best
}

fn append_hypothesis_inliers(
    csv: &mut String,
    first_index: usize,
    second_index: usize,
    rank: usize,
    first: &[Feature],
    second: &[Feature],
    hypothesis: &RansacHypothesis,
) {
    for (match_index, inlier) in hypothesis.inliers.iter().enumerate() {
        let first_feature = &first[inlier.a];
        let second_feature = &second[inlier.b];
        let (predicted_x, predicted_y) = hypothesis
            .transform
            .transform_point(first_feature.x as f64, first_feature.y as f64);
        let residual =
            (predicted_x - second_feature.x as f64).hypot(predicted_y - second_feature.y as f64);
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.2},{},{},{},{},{:.2},{:.2},{:.2}\n",
            frame_name(first_index),
            frame_name(second_index),
            rank,
            match_index,
            inlier.a,
            inlier.b,
            inlier.distance,
            first_feature.x,
            first_feature.y,
            second_feature.x,
            second_feature.y,
            predicted_x,
            predicted_y,
            residual,
        ));
    }
}
