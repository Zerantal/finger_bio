use std::path::PathBuf;

use clap::{Args, ValueEnum};
use finger_bio_core::DescriptorMode;

use super::*;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum TemplateSelectionChoice {
    Supported,
    #[default]
    Coverage,
    All,
}

#[derive(Clone, Debug, Args)]
pub struct FrameVerifyArgs {
    /// Enrollment capture directory.
    enrollment: PathBuf,
    /// Probe capture directories or explicit raw/PGM paths.
    #[arg(required = true, num_args = 1..)]
    probes: Vec<PathBuf>,
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, value_enum, default_value_t = FrameDescriptorChoice::Hybrid)]
    descriptor_mode: FrameDescriptorChoice,
    /// Disable the bounded Profile-descriptor witness used with Hybrid verification.
    #[arg(long)]
    no_profile_witness: bool,
    #[arg(long, default_value_t = 64)]
    max_features: usize,
    #[arg(long, default_value_t = 75.0)]
    min_response_pct: f64,
    #[arg(long, default_value_t = 0.18)]
    min_coherence: f64,
    #[arg(long, default_value_t = 2)]
    nonmax_radius: usize,
    /// Use ridge-aware foreground eligibility for keypoint extraction.
    #[arg(long)]
    ridge_foreground: bool,
    /// Enrollment subtemplates eligible for independent verification.
    #[arg(long, value_enum, default_value_t = TemplateSelectionChoice::Coverage)]
    template_selection: TemplateSelectionChoice,
    /// Maximum subtemplates retained by coverage-aware selection.
    #[arg(long, default_value_t = 18)]
    max_subtemplates: usize,
    /// Optional stitching and edge-threshold configuration.
    #[arg(long)]
    params: Option<PathBuf>,
}

pub fn run_frame_verify_command(arguments: &FrameVerifyArgs) -> AppResult<()> {
    if arguments.max_subtemplates == 0 {
        return Err("max-subtemplates must be positive".into());
    }
    fs::create_dir_all(&arguments.output_dir)?;
    let feature_config = frame_feature_config(
        arguments.descriptor_mode,
        FrameFeatureOptions {
            max_features: arguments.max_features,
            min_response_percentile: arguments.min_response_pct,
            min_coherence: arguments.min_coherence,
            nonmax_radius: arguments.nonmax_radius,
            ridge_foreground: arguments.ridge_foreground,
            topology_polarity: TopologyPolarity::BrightLines,
            topology_thinning: Default::default(),
            topology_thinning_scale: 1,
        },
    );
    let enrollment_paths = discover_frame_paths(std::slice::from_ref(&arguments.enrollment))?;
    let probe_paths = discover_frame_paths(&arguments.probes)?;
    let enrollment = load_frames(&enrollment_paths, feature_config)?;
    let probes = load_frames(&probe_paths, feature_config)?;
    let profile_witness_enabled =
        matches!(arguments.descriptor_mode, FrameDescriptorChoice::Hybrid)
            && !arguments.no_profile_witness;
    let profile_frames = if profile_witness_enabled {
        let profile_config = FeatureConfig {
            descriptor_mode: DescriptorMode::Profile,
            ..feature_config
        };
        Some((
            load_frames(&enrollment_paths, profile_config)?,
            load_frames(&probe_paths, profile_config)?,
        ))
    } else {
        None
    };
    let params = if let Some(path) = &arguments.params {
        StitchParams::from_file(path)?
    } else {
        StitchParams::default()
    };
    let measurement = params.to_measurement_config();
    let acceptance = params.to_acceptance_config();
    let verification_policy = VerificationPolicy::default();
    let mut enrollment_edges = measure_descriptor_edges(&enrollment, measurement);
    apply_edge_acceptance(enrollment.len(), &mut enrollment_edges, acceptance);
    let enrollment_poses = build_frame_poses(enrollment.len(), &enrollment_edges);
    let (components, component_ids) = frame_component_map(enrollment.len(), &enrollment_edges);
    let selected = select_template_indexes(
        &enrollment,
        &enrollment_edges,
        &components,
        &component_ids,
        arguments.template_selection,
        arguments.max_subtemplates,
    );
    write_template_selection_csv(
        &arguments.output_dir,
        &enrollment,
        &enrollment_edges,
        &components,
        &component_ids,
        &selected,
    )?;
    let descriptor_rarity = enrollment_descriptor_rarity(&enrollment, &component_ids, 32);
    write_descriptor_rarity_csv(
        &arguments.output_dir,
        &enrollment,
        &component_ids,
        &descriptor_rarity,
    )?;
    let mut fixed_accepts = vec![0_usize; enrollment.len()];
    let mut verification_writer =
        csv::Writer::from_path(arguments.output_dir.join("verification.csv"))?;
    verification_writer.write_record([
        "probe",
        "best_subtemplate",
        "best_score",
        "best_inliers",
        "best_hamming",
        "best_orientation_rms_deg",
        "best_pair_distance_rms",
        "best_neighbor_consistency",
        "best_geometry_score",
        "best_rare_inliers",
        "best_rarity_sum",
        "best_rarity_mean",
        "independent_hits",
        "corroborated_component",
        "corroborated_hits",
        "rarity_secondary_hits",
        "rarity_rescued",
        "profile_witness_hits",
        "profile_witness_accepted",
        "aggregate_accepted",
    ])?;
    let mut pairwise_writer =
        csv::Writer::from_path(arguments.output_dir.join("pairwise-verification.csv"))?;
    pairwise_writer.write_record([
        "probe",
        "subtemplate",
        "score",
        "inliers",
        "avg_hamming",
        "orientation_rms_deg",
        "pair_distance_rms",
        "residual_rms",
        "inlier_spread",
        "neighbor_consistency",
        "geometry_score",
        "rare_inliers",
        "rarity_sum",
        "rarity_mean",
        "graph_strict",
        "legacy_composite",
        "independent_accept",
        "rarity_secondary_edge",
    ])?;
    let mut profile_pairwise_writer = if profile_witness_enabled {
        let mut writer = csv::Writer::from_path(
            arguments
                .output_dir
                .join("profile-pairwise-verification.csv"),
        )?;
        writer.write_record([
            "probe",
            "subtemplate",
            "score",
            "inliers",
            "avg_hamming",
            "orientation_rms_deg",
            "pair_distance_rms",
            "residual_rms",
            "inlier_spread",
            "neighbor_consistency",
            "geometry_score",
            "profile_witness_accept",
        ])?;
        Some(writer)
    } else {
        None
    };
    let mut aggregate_accepts = 0_usize;
    let mut rarity_rescued_probes = 0_usize;
    let mut profile_witness_accepts = 0_usize;

    for (probe_index, probe) in probes.iter().enumerate() {
        let pair_edges: Vec<_> = selected
            .iter()
            .map(|enrollment_index| {
                measure_descriptor_edge(
                    DescriptorEvidence {
                        index: *enrollment_index,
                        dimensions: FT9201_IMAGE_DIMENSIONS,
                        features: &enrollment[*enrollment_index].features,
                    },
                    DescriptorEvidence {
                        index: enrollment.len(),
                        dimensions: FT9201_IMAGE_DIMENSIONS,
                        features: &probe.features,
                    },
                    measurement,
                )
            })
            .collect();
        let rarity_evidence: Vec<_> = selected
            .iter()
            .map(|enrollment_index| {
                verification_rarity_evidence(
                    &enrollment[*enrollment_index].features,
                    &probe.features,
                    measurement,
                    &descriptor_rarity[*enrollment_index],
                )
            })
            .collect();
        let independent: Vec<_> = pair_edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| verification_policy.independent_edge(edge))
            .collect();
        for (edge_index, edge) in pair_edges.iter().enumerate() {
            let rarity = rarity_evidence[edge_index];
            pairwise_writer.write_record([
                probe.path.display().to_string(),
                frame_name(selected[edge_index]),
                format!("{:.2}", edge.score),
                edge.inliers.to_string(),
                format!("{:.2}", edge.average_hamming),
                format!("{:.2}", edge.orientation_rms_degrees),
                format!("{:.2}", edge.pair_distance_rms),
                format!("{:.2}", edge.residual_rms),
                format!("{:.2}", edge.inlier_spread),
                format!("{:.3}", edge.neighbor_consistency),
                format!("{:.2}", edge.geometry_score),
                rarity.rare_inliers.to_string(),
                format!("{:.3}", rarity.rarity_sum),
                format!("{:.3}", rarity.rarity_mean),
                yes_no(verification_policy.strict_edge(edge, acceptance)).to_owned(),
                yes_no(verification_policy.legacy_composite_edge(edge)).to_owned(),
                yes_no(verification_policy.independent_edge(edge)).to_owned(),
                yes_no(verification_policy.rarity_secondary_edge(edge, rarity)).to_owned(),
            ])?;
        }
        for (edge_index, _) in &independent {
            fixed_accepts[selected[*edge_index]] += 1;
        }
        let (component, corroborated_hits) = best_probe_pose_support(
            &pair_edges,
            &selected,
            &component_ids,
            &enrollment_poses,
            acceptance,
        );
        let rarity_secondary_hits = pair_edges
            .iter()
            .zip(&rarity_evidence)
            .filter(|(edge, rarity)| verification_policy.rarity_secondary_edge(edge, **rarity))
            .count();
        let rarity_rescued =
            independent.is_empty() && corroborated_hits < 2 && rarity_secondary_hits >= 2;
        let mut profile_witness_hits = 0;
        if let Some((profile_enrollment, profile_probes)) = &profile_frames {
            for (edge_index, enrollment_index) in selected.iter().enumerate() {
                let edge = measure_descriptor_edge(
                    DescriptorEvidence {
                        index: *enrollment_index,
                        dimensions: FT9201_IMAGE_DIMENSIONS,
                        features: &profile_enrollment[*enrollment_index].features,
                    },
                    DescriptorEvidence {
                        index: profile_enrollment.len(),
                        dimensions: FT9201_IMAGE_DIMENSIONS,
                        features: &profile_probes[probe_index].features,
                    },
                    measurement,
                );
                let accepted = verification_policy.profile_witness_edge(&edge);
                if let Some(writer) = &mut profile_pairwise_writer {
                    writer.write_record([
                        probe.path.display().to_string(),
                        frame_name(selected[edge_index]),
                        format!("{:.2}", edge.score),
                        edge.inliers.to_string(),
                        format!("{:.2}", edge.average_hamming),
                        format!("{:.2}", edge.orientation_rms_degrees),
                        format!("{:.2}", edge.pair_distance_rms),
                        format!("{:.2}", edge.residual_rms),
                        format!("{:.2}", edge.inlier_spread),
                        format!("{:.3}", edge.neighbor_consistency),
                        format!("{:.2}", edge.geometry_score),
                        yes_no(accepted).to_owned(),
                    ])?;
                }
                profile_witness_hits += usize::from(accepted);
            }
        }
        let profile_witness_accepted = profile_witness_hits > 0;
        let aggregate_accepted = !independent.is_empty()
            || corroborated_hits >= 2
            || rarity_rescued
            || profile_witness_accepted;
        aggregate_accepts += usize::from(aggregate_accepted);
        rarity_rescued_probes += usize::from(rarity_rescued);
        profile_witness_accepts += usize::from(profile_witness_accepted);
        let best = pair_edges
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.score.total_cmp(&right.score));
        let (
            best_name,
            best_score,
            best_inliers,
            best_hamming,
            best_orientation,
            best_pair_distance,
            best_neighbor,
            best_geometry,
            best_rare_inliers,
            best_rarity_sum,
            best_rarity_mean,
        ) = best.map_or_else(
            || (String::new(), 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0),
            |(edge_index, edge)| {
                let rarity = rarity_evidence[edge_index];
                (
                    frame_name(selected[edge_index]),
                    edge.score,
                    edge.inliers,
                    edge.average_hamming,
                    edge.orientation_rms_degrees,
                    edge.pair_distance_rms,
                    edge.neighbor_consistency,
                    edge.geometry_score,
                    rarity.rare_inliers,
                    rarity.rarity_sum,
                    rarity.rarity_mean,
                )
            },
        );
        verification_writer.write_record([
            probe.path.display().to_string(),
            best_name,
            format!("{:.2}", best_score),
            best_inliers.to_string(),
            format!("{:.2}", best_hamming),
            format!("{:.2}", best_orientation),
            format!("{:.2}", best_pair_distance),
            format!("{:.3}", best_neighbor),
            format!("{:.2}", best_geometry),
            best_rare_inliers.to_string(),
            format!("{:.3}", best_rarity_sum),
            format!("{:.3}", best_rarity_mean),
            independent.len().to_string(),
            component.map_or_else(String::new, |value| value.to_string()),
            corroborated_hits.to_string(),
            rarity_secondary_hits.to_string(),
            yes_no(rarity_rescued).to_owned(),
            profile_witness_hits.to_string(),
            yes_no(profile_witness_accepted).to_owned(),
            yes_no(aggregate_accepted).to_owned(),
        ])?;
    }
    verification_writer.flush()?;
    pairwise_writer.flush()?;
    if let Some(mut writer) = profile_pairwise_writer {
        writer.flush()?;
    }
    let (best_fixed_index, best_fixed_accepts) = fixed_accepts
        .iter()
        .copied()
        .enumerate()
        .max_by_key(|(_, accepts)| *accepts)
        .unwrap_or((0, 0));
    let report = format!(
        "FT9201 descriptor-only template verification\n=============================================\n\nenrollment_frames: {}\nselected_subtemplates: {}\ntemplate_selection: {:?}\nmax_subtemplates: {}\nenrollment_components: {}\nprobes: {}\naggregate_accepts: {}\nrarity_rescued_probes: {}\nprofile_witness_enabled: {}\nprofile_witness_accepts: {}\nbest_fixed_subtemplate: {}\nbest_fixed_subtemplate_accepts: {}\nridge_foreground: {}\n\nAggregate acceptance requires one independently accepted Hybrid subtemplate edge, at least two relaxed Hybrid descriptor edges whose predicted probe poses agree inside one accepted enrollment component, two rarity-qualified Hybrid secondary edges, or one bounded Profile witness.\n\nIndependent Hybrid edge policy:\n- inliers >= 5 and average_hamming <= 32; or\n- inliers >= 4 and average_hamming <= 14; or\n- inliers >= 3 and average_hamming <= 10;\nplus pair_distance_rms <= 4, residual_rms <= 6, inlier_spread >= 8, neighbor_consistency >= 0.25, and geometry_score >= 40.\n\nA Profile witness requires one independent edge with inliers >= 5 and average_hamming <= 16 plus the same geometry gates. Profile corroboration and rarity rescue are not allowed.\n\nRarity rescue requires two edges with inliers >= 3, average_hamming <= 32, the same geometry gates, rarity_sum >= 1.2, rarity_mean >= 0.4, and at least one rare inlier. There is no orientation prior.\n\nSource pixels are not used for enrollment graph measurement or verification.\n",
        enrollment.len(),
        selected.len(),
        arguments.template_selection,
        arguments.max_subtemplates,
        components.len(),
        probes.len(),
        aggregate_accepts,
        rarity_rescued_probes,
        yes_no(profile_witness_enabled),
        profile_witness_accepts,
        frame_name(best_fixed_index),
        best_fixed_accepts,
        yes_no(arguments.ridge_foreground),
    );
    fs::write(arguments.output_dir.join("verification-report.txt"), report)?;
    println!(
        "verified {} probe frame(s): aggregate={} best-fixed={} output={}",
        probes.len(),
        aggregate_accepts,
        best_fixed_accepts,
        arguments.output_dir.display()
    );
    Ok(())
}

fn measure_descriptor_edges(
    frames: &[FrameInput],
    measurement: EdgeMeasurementConfig,
) -> Vec<MosaicEdge> {
    (0..frames.len())
        .flat_map(|first| (first + 1..frames.len()).map(move |second| (first, second)))
        .map(|(first, second)| {
            measure_descriptor_edge(
                DescriptorEvidence {
                    index: first,
                    dimensions: FT9201_IMAGE_DIMENSIONS,
                    features: &frames[first].features,
                },
                DescriptorEvidence {
                    index: second,
                    dimensions: FT9201_IMAGE_DIMENSIONS,
                    features: &frames[second].features,
                },
                measurement,
            )
        })
        .collect()
}

fn select_template_indexes(
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    components: &[Vec<usize>],
    component_ids: &[usize],
    selection: TemplateSelectionChoice,
    max_subtemplates: usize,
) -> Vec<usize> {
    if matches!(selection, TemplateSelectionChoice::All) {
        return (0..frames.len()).collect();
    }
    let mut supported: Vec<_> = (0..frames.len())
        .filter(|index| components[component_ids[*index] - 1].len() > 1)
        .collect();
    sort_template_indexes(&mut supported, frames, edges);
    if matches!(selection, TemplateSelectionChoice::Supported) {
        supported.sort_unstable();
        return supported;
    }
    let mut isolated: Vec<_> = (0..frames.len())
        .filter(|index| components[component_ids[*index] - 1].len() == 1)
        .collect();
    sort_template_indexes(&mut isolated, frames, edges);
    bound_template_indexes(supported, isolated, max_subtemplates.min(frames.len()))
}

fn bound_template_indexes(
    mut supported: Vec<usize>,
    isolated: Vec<usize>,
    maximum: usize,
) -> Vec<usize> {
    supported.extend(isolated);
    supported.truncate(maximum);
    supported.sort_unstable();
    supported
}

fn sort_template_indexes(indexes: &mut [usize], frames: &[FrameInput], edges: &[MosaicEdge]) {
    indexes.sort_by(|left, right| {
        template_quality(*right, frames, edges)
            .total_cmp(&template_quality(*left, frames, edges))
            .then_with(|| left.cmp(right))
    });
}

fn template_quality(index: usize, frames: &[FrameInput], edges: &[MosaicEdge]) -> f64 {
    let accepted_support = edges
        .iter()
        .filter(|edge| edge.accepted && (edge.a == index || edge.b == index))
        .map(|edge| edge.score)
        .sum::<f64>();
    let mean_coherence = frames[index]
        .features
        .iter()
        .map(|feature| feature.coherence)
        .sum::<f64>()
        / frames[index].features.len().max(1) as f64;
    let cells = feature_grid_occupancy(&frames[index].features, WIDTH, HEIGHT, 4, 5);
    accepted_support
        + cells as f64 * 100.0
        + mean_coherence * 100.0
        + frames[index].features.len() as f64
}

fn write_template_selection_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    components: &[Vec<usize>],
    component_ids: &[usize],
    selected: &[usize],
) -> AppResult<()> {
    let selected: std::collections::HashSet<_> = selected.iter().copied().collect();
    let mut writer = csv::Writer::from_path(output_dir.join("template-subtemplates.csv"))?;
    writer.write_record([
        "subtemplate",
        "selected",
        "graph_supported",
        "component_id",
        "component_size",
        "features",
        "feature_cells_4x5",
        "mean_coherence",
        "accepted_degree",
        "quality_score",
        "source_image",
    ])?;
    for (index, frame) in frames.iter().enumerate() {
        let component_id = component_ids[index];
        let component_size = components[component_id - 1].len();
        let mean_coherence = frame
            .features
            .iter()
            .map(|feature| feature.coherence)
            .sum::<f64>()
            / frame.features.len().max(1) as f64;
        let accepted_degree = edges
            .iter()
            .filter(|edge| edge.accepted && (edge.a == index || edge.b == index))
            .count();
        writer.write_record([
            frame_name(index),
            yes_no(selected.contains(&index)).to_owned(),
            yes_no(component_size > 1).to_owned(),
            component_id.to_string(),
            component_size.to_string(),
            frame.features.len().to_string(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5).to_string(),
            format!("{:.4}", mean_coherence),
            accepted_degree.to_string(),
            format!("{:.2}", template_quality(index, frames, edges)),
            frame.path.display().to_string(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn enrollment_descriptor_rarity(
    frames: &[FrameInput],
    component_ids: &[usize],
    close_hamming: usize,
) -> Vec<Vec<DescriptorRarity>> {
    frames
        .iter()
        .enumerate()
        .map(|(frame_index, frame)| {
            frame
                .features
                .iter()
                .map(|feature| {
                    let matching_frames: Vec<_> = frames
                        .iter()
                        .enumerate()
                        .filter(|(other_index, other)| {
                            *other_index != frame_index
                                && other.features.iter().any(|candidate| {
                                    feature.descriptor.hamming_distance(&candidate.descriptor)
                                        <= close_hamming
                                })
                        })
                        .map(|(other_index, _)| other_index)
                        .collect();
                    let frame_frequency = matching_frames.len();
                    let cross_component_frequency = matching_frames
                        .iter()
                        .filter(|other_index| {
                            component_ids[**other_index] != component_ids[frame_index]
                        })
                        .count();
                    let weight = descriptor_rarity_weight(frames.len(), frame_frequency);
                    DescriptorRarity {
                        frame_frequency,
                        cross_component_frequency,
                        weight,
                    }
                })
                .collect()
        })
        .collect()
}

fn write_descriptor_rarity_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    component_ids: &[usize],
    rarity: &[Vec<DescriptorRarity>],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("descriptor-rarity.csv"))?;
    writer.write_record([
        "subtemplate",
        "feature_index",
        "x",
        "y",
        "component_id",
        "frame_frequency",
        "cross_component_frequency",
        "rarity_weight",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (feature_index, feature) in frame.features.iter().enumerate() {
            let value = rarity[frame_index][feature_index];
            writer.write_record([
                frame_name(frame_index),
                feature_index.to_string(),
                feature.x.to_string(),
                feature.y.to_string(),
                component_ids[frame_index].to_string(),
                value.frame_frequency.to_string(),
                value.cross_component_frequency.to_string(),
                format!("{:.4}", value.weight),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_template_selection_keeps_supported_frames_first() {
        assert_eq!(
            bound_template_indexes(vec![2, 0], vec![3, 1], 3),
            vec![0, 2, 3]
        );
    }
}
