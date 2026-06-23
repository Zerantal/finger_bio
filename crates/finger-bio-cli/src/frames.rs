#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};

use crate::stitch::StitchParams;
use finger_bio_core::{
    DescriptorEvidence, DescriptorMode, EdgeAcceptanceConfig, EdgeEvidenceKind,
    EdgeMeasurementConfig, FT9201_IMAGE_DIMENSIONS, Feature, FeatureConfig, ForegroundConfig,
    GrayImage, MosaicEdge, PatchEvidence, SimilarityTransform, apply_edge_acceptance,
    connected_components, extract_features, feature_spread, match_features,
    measure_descriptor_edge, measure_mosaic_edge, ransac_similarity, transform_angle_error_degrees,
    transform_translation_error,
};

type AppError = Box<dyn Error + Send + Sync>;
type AppResult<T> = Result<T, AppError>;

const WIDTH: usize = FT9201_IMAGE_DIMENSIONS.width;
const HEIGHT: usize = FT9201_IMAGE_DIMENSIONS.height;
const FRAME_PIXELS: usize = WIDTH * HEIGHT;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum FrameDescriptorChoice {
    Random,
    Context,
    #[default]
    Hybrid,
    Profile,
    Structural,
}

impl From<FrameDescriptorChoice> for DescriptorMode {
    fn from(value: FrameDescriptorChoice) -> Self {
        match value {
            FrameDescriptorChoice::Random => Self::Random,
            FrameDescriptorChoice::Context => Self::Context,
            FrameDescriptorChoice::Hybrid => Self::Hybrid,
            FrameDescriptorChoice::Profile => Self::Profile,
            FrameDescriptorChoice::Structural => Self::Structural,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum TemplateSelectionChoice {
    Supported,
    #[default]
    Coverage,
    All,
}

#[derive(Clone, Debug, Args)]
pub struct FrameStitchArgs {
    /// Capture directories or explicit raw/PGM frame paths.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = FrameDescriptorChoice::Hybrid)]
    descriptor_mode: FrameDescriptorChoice,
    /// Maximum keypoints retained per frame.
    #[arg(long, default_value_t = 64)]
    max_features: usize,
    /// Percentile of eligible detector responses used as the keypoint floor.
    #[arg(long, default_value_t = 75.0)]
    min_response_pct: f64,
    /// Minimum local ridge-orientation coherence at a keypoint.
    #[arg(long, default_value_t = 0.18)]
    min_coherence: f64,
    /// Minimum keypoint distance and non-maximum suppression radius.
    #[arg(long, default_value_t = 2)]
    nonmax_radius: usize,
    /// Use ridge-aware foreground eligibility for keypoint extraction.
    #[arg(long)]
    ridge_foreground: bool,
    /// Legacy mode: allow enhanced frame pixels to validate descriptor matches.
    #[arg(long)]
    image_assisted: bool,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    params: Option<PathBuf>,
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

#[derive(Clone, Debug, Args)]
pub struct CoverageAnalyzeArgs {
    /// Capture directories or explicit raw/PGM frame paths.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = FrameDescriptorChoice::Hybrid)]
    descriptor_mode: FrameDescriptorChoice,
    #[arg(long, default_value_t = 20_000)]
    target_pixels: usize,
    #[arg(long, default_value_t = 40)]
    min_spread95: usize,
}

#[derive(Clone)]
struct FrameInput {
    path: PathBuf,
    raw: GrayImage,
    normalized: GrayImage,
    gabor: GrayImage,
    foreground: GrayImage,
    features: Vec<Feature>,
    foreground_coverage: f64,
}

#[derive(Clone, Copy)]
struct FrameStats {
    minimum: u8,
    maximum: u8,
    p05: u8,
    p95: u8,
    spread95: u8,
    mean: f64,
}

#[derive(Clone, Copy)]
struct Match {
    score: f64,
    dx: isize,
    dy: isize,
    angle_degrees: f64,
    overlap: usize,
}

#[derive(Clone, Copy)]
struct Placement {
    order: usize,
    frame: usize,
    parent: Option<usize>,
    score: f64,
    x: isize,
    y: isize,
    rotation_degrees: f64,
    dx: isize,
    dy: isize,
    overlap: usize,
    unique_pixels: usize,
    coverage_score: f64,
}

#[derive(Clone, Copy)]
struct ExpansionPrediction {
    edge_index: usize,
    known: usize,
    outside: usize,
    pose: SimilarityTransform,
}

#[derive(Clone, Copy, Debug)]
struct DescriptorRarity {
    frame_frequency: usize,
    cross_component_frequency: usize,
    weight: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct RarityEvidence {
    rare_inliers: usize,
    rarity_sum: f64,
    rarity_mean: f64,
}

pub fn run_frame_stitch_command(arguments: &FrameStitchArgs) -> AppResult<()> {
    let frame_paths = discover_frame_paths(&arguments.inputs)?;
    let output_dir = resolve_output_dir(&arguments.inputs, arguments.output_dir.as_deref())?;
    fs::create_dir_all(&output_dir)?;
    let frames = load_frames(
        &frame_paths,
        FeatureConfig {
            max_features: arguments.max_features,
            min_response_percentile: arguments.min_response_pct,
            min_coherence: arguments.min_coherence,
            nonmax_radius: arguments.nonmax_radius,
            descriptor_mode: arguments.descriptor_mode.into(),
            foreground: ForegroundConfig {
                ridge_filter: arguments.ridge_foreground,
                ..ForegroundConfig::default()
            },
            ..FeatureConfig::default()
        },
    )?;
    let params = if let Some(params_path) = &arguments.params {
        StitchParams::from_file(params_path)?
    } else {
        StitchParams::default()
    };
    write_frame_stitch(&frames, &output_dir, &params, arguments.image_assisted)?;
    println!(
        "stitched {} frame(s) into {}",
        frames.len(),
        output_dir.display()
    );
    println!("wrote {}", output_dir.join("contact-sheet.pgm").display());
    println!("wrote {}", output_dir.join("mosaic.pgm").display());
    println!("wrote {}", output_dir.join("stitch-report.txt").display());
    Ok(())
}

pub fn run_frame_verify_command(arguments: &FrameVerifyArgs) -> AppResult<()> {
    if arguments.max_subtemplates == 0 {
        return Err("max-subtemplates must be positive".into());
    }
    fs::create_dir_all(&arguments.output_dir)?;
    let feature_config = FeatureConfig {
        max_features: arguments.max_features,
        min_response_percentile: arguments.min_response_pct,
        min_coherence: arguments.min_coherence,
        nonmax_radius: arguments.nonmax_radius,
        descriptor_mode: arguments.descriptor_mode.into(),
        foreground: ForegroundConfig {
            ridge_filter: arguments.ridge_foreground,
            ..ForegroundConfig::default()
        },
        ..FeatureConfig::default()
    };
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
    let mut csv = String::from(
        "probe,best_subtemplate,best_score,best_inliers,best_hamming,best_orientation_rms_deg,best_pair_distance_rms,best_neighbor_consistency,best_geometry_score,best_rare_inliers,best_rarity_sum,best_rarity_mean,independent_hits,corroborated_component,corroborated_hits,rarity_secondary_hits,rarity_rescued,profile_witness_hits,profile_witness_accepted,aggregate_accepted\n",
    );
    let mut pairwise_csv = String::from(
        "probe,subtemplate,score,inliers,avg_hamming,orientation_rms_deg,pair_distance_rms,residual_rms,inlier_spread,neighbor_consistency,geometry_score,rare_inliers,rarity_sum,rarity_mean,graph_strict,legacy_composite,independent_accept,rarity_secondary_edge\n",
    );
    let mut profile_pairwise_csv = String::from(
        "probe,subtemplate,score,inliers,avg_hamming,orientation_rms_deg,pair_distance_rms,residual_rms,inlier_spread,neighbor_consistency,geometry_score,profile_witness_accept\n",
    );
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
            .filter(|(_, edge)| verification_independent_accept(edge))
            .collect();
        for (edge_index, edge) in pair_edges.iter().enumerate() {
            let rarity = rarity_evidence[edge_index];
            pairwise_csv.push_str(&format!(
                "{},{},{:.2},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},{},{:.3},{:.3},{},{},{},{}\n",
                csv_escape(&probe.path.display().to_string()),
                frame_name(selected[edge_index]),
                edge.score,
                edge.inliers,
                edge.average_hamming,
                edge.orientation_rms_degrees,
                edge.pair_distance_rms,
                edge.residual_rms,
                edge.inlier_spread,
                edge.neighbor_consistency,
                edge.geometry_score,
                rarity.rare_inliers,
                rarity.rarity_sum,
                rarity.rarity_mean,
                yes_no(verification_strict(edge, acceptance)),
                yes_no(verification_legacy_composite(edge)),
                yes_no(verification_independent_accept(edge)),
                yes_no(verification_rarity_secondary_edge(edge, rarity)),
            ));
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
            .filter(|(edge, rarity)| verification_rarity_secondary_edge(edge, **rarity))
            .count();
        let rarity_rescued =
            independent.is_empty() && corroborated_hits < 2 && rarity_secondary_hits >= 2;
        let profile_witness_hits =
            if let Some((profile_enrollment, profile_probes)) = &profile_frames {
                selected
                    .iter()
                    .map(|enrollment_index| {
                        measure_descriptor_edge(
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
                        )
                    })
                    .enumerate()
                    .filter(|(edge_index, edge)| {
                        let accepted = verification_profile_witness_accept(edge);
                        profile_pairwise_csv.push_str(&format!(
                            "{},{},{:.2},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},{}\n",
                            csv_escape(&probe.path.display().to_string()),
                            frame_name(selected[*edge_index]),
                            edge.score,
                            edge.inliers,
                            edge.average_hamming,
                            edge.orientation_rms_degrees,
                            edge.pair_distance_rms,
                            edge.residual_rms,
                            edge.inlier_spread,
                            edge.neighbor_consistency,
                            edge.geometry_score,
                            yes_no(accepted),
                        ));
                        accepted
                    })
                    .count()
            } else {
                0
            };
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
        csv.push_str(&format!(
            "{},{},{:.2},{},{:.2},{:.2},{:.2},{:.3},{:.2},{},{:.3},{:.3},{},{},{},{},{},{},{},{}\n",
            csv_escape(&probe.path.display().to_string()),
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
            independent.len(),
            component.map_or_else(String::new, |value| value.to_string()),
            corroborated_hits,
            rarity_secondary_hits,
            yes_no(rarity_rescued),
            profile_witness_hits,
            yes_no(profile_witness_accepted),
            yes_no(aggregate_accepted),
        ));
    }
    fs::write(arguments.output_dir.join("verification.csv"), csv)?;
    fs::write(
        arguments.output_dir.join("pairwise-verification.csv"),
        pairwise_csv,
    )?;
    if profile_witness_enabled {
        fs::write(
            arguments
                .output_dir
                .join("profile-pairwise-verification.csv"),
            profile_pairwise_csv,
        )?;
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
    let mut csv = String::from(
        "subtemplate,selected,graph_supported,component_id,component_size,features,feature_cells_4x5,mean_coherence,accepted_degree,quality_score,source_image\n",
    );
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
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.4},{},{:.2},{}\n",
            frame_name(index),
            yes_no(selected.contains(&index)),
            yes_no(component_size > 1),
            component_id,
            component_size,
            frame.features.len(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5),
            mean_coherence,
            accepted_degree,
            template_quality(index, frames, edges),
            csv_escape(&frame.path.display().to_string()),
        ));
    }
    fs::write(output_dir.join("template-subtemplates.csv"), csv)?;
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

fn descriptor_rarity_weight(frame_count: usize, frame_frequency: usize) -> f64 {
    let normalization = ((frame_count + 1) as f64).ln() + 1.0;
    (((frame_count + 1) as f64 / (frame_frequency + 1) as f64).ln() + 1.0) / normalization
}

fn verification_rarity_evidence(
    enrollment: &[Feature],
    probe: &[Feature],
    measurement: EdgeMeasurementConfig,
    rarity: &[DescriptorRarity],
) -> RarityEvidence {
    let matches = match_features(enrollment, probe, measurement.matching);
    let ransac = ransac_similarity(enrollment, probe, &matches, measurement.ransac_error);
    let rarity_sum = ransac
        .inliers
        .iter()
        .map(|inlier| rarity[inlier.a].weight)
        .sum::<f64>();
    RarityEvidence {
        rare_inliers: ransac
            .inliers
            .iter()
            .filter(|inlier| rarity[inlier.a].frame_frequency <= 1)
            .count(),
        rarity_sum,
        rarity_mean: if ransac.inliers.is_empty() {
            0.0
        } else {
            rarity_sum / ransac.inliers.len() as f64
        },
    }
}

fn write_descriptor_rarity_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    component_ids: &[usize],
    rarity: &[Vec<DescriptorRarity>],
) -> AppResult<()> {
    let mut csv = String::from(
        "subtemplate,feature_index,x,y,component_id,frame_frequency,cross_component_frequency,rarity_weight\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (feature_index, feature) in frame.features.iter().enumerate() {
            let value = rarity[frame_index][feature_index];
            csv.push_str(&format!(
                "{},{},{},{},{},{},{},{:.4}\n",
                frame_name(frame_index),
                feature_index,
                feature.x,
                feature.y,
                component_ids[frame_index],
                value.frame_frequency,
                value.cross_component_frequency,
                value.weight,
            ));
        }
    }
    fs::write(output_dir.join("descriptor-rarity.csv"), csv)?;
    Ok(())
}

fn verification_strict(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> bool {
    edge.base_accepted
        && edge.inliers >= config.base_min_inliers
        && edge.geometry_score >= config.min_geometry
        && edge.neighbor_consistency >= config.min_neighbor
}

fn verification_legacy_composite(edge: &MosaicEdge) -> bool {
    (edge.inliers >= 5 && edge.average_hamming <= 32.0)
        || (edge.inliers >= 4 && edge.average_hamming <= 16.0)
        || (edge.inliers >= 3 && edge.average_hamming <= 12.0)
}

fn verification_independent_accept(edge: &MosaicEdge) -> bool {
    verification_metrics_accept(
        edge.inliers,
        edge.average_hamming,
        edge.pair_distance_rms,
        edge.residual_rms,
        edge.inlier_spread,
        edge.neighbor_consistency,
        edge.geometry_score,
    )
}

fn verification_profile_witness_accept(edge: &MosaicEdge) -> bool {
    verification_profile_metrics_accept(
        edge.inliers,
        edge.average_hamming,
        edge.pair_distance_rms,
        edge.residual_rms,
        edge.inlier_spread,
        edge.neighbor_consistency,
        edge.geometry_score,
    )
}

fn verification_profile_metrics_accept(
    inliers: usize,
    average_hamming: f64,
    pair_distance_rms: f64,
    residual_rms: f64,
    inlier_spread: f64,
    neighbor_consistency: f64,
    geometry_score: f64,
) -> bool {
    inliers >= 5
        && average_hamming <= 16.0
        && pair_distance_rms <= 4.0
        && residual_rms <= 6.0
        && inlier_spread >= 8.0
        && neighbor_consistency >= 0.25
        && geometry_score >= 40.0
}

fn verification_rarity_secondary_edge(edge: &MosaicEdge, rarity: RarityEvidence) -> bool {
    edge.inliers >= 3
        && edge.average_hamming <= 32.0
        && edge.pair_distance_rms <= 4.0
        && edge.residual_rms <= 6.0
        && edge.inlier_spread >= 8.0
        && edge.neighbor_consistency >= 0.25
        && edge.geometry_score >= 40.0
        && rarity.rare_inliers >= 1
        && rarity.rarity_sum >= 1.2
        && rarity.rarity_mean >= 0.4
}

fn verification_metrics_accept(
    inliers: usize,
    average_hamming: f64,
    pair_distance_rms: f64,
    residual_rms: f64,
    inlier_spread: f64,
    neighbor_consistency: f64,
    geometry_score: f64,
) -> bool {
    ((inliers >= 5 && average_hamming <= 32.0)
        || (inliers >= 4 && average_hamming <= 14.0)
        || (inliers >= 3 && average_hamming <= 10.0))
        && pair_distance_rms <= 4.0
        && residual_rms <= 6.0
        && inlier_spread >= 8.0
        && neighbor_consistency >= 0.25
        && geometry_score >= 40.0
}

fn best_probe_pose_support(
    edges: &[MosaicEdge],
    enrollment_indexes: &[usize],
    component_ids: &[usize],
    enrollment_poses: &[Option<SimilarityTransform>],
    config: EdgeAcceptanceConfig,
) -> (Option<usize>, usize) {
    let mut predictions: HashMap<usize, Vec<(usize, SimilarityTransform)>> = HashMap::new();
    for (edge_index, edge) in edges.iter().enumerate() {
        if !edge.descriptor_corroboration_candidate {
            continue;
        }
        let enrollment_index = enrollment_indexes[edge_index];
        let Some(enrollment_pose) = enrollment_poses[enrollment_index] else {
            continue;
        };
        predictions
            .entry(component_ids[enrollment_index])
            .or_default()
            .push((
                edge_index,
                enrollment_pose.compose(edge.transform_ab.inverse()),
            ));
    }
    let mut best = (None, 0_usize, 0_usize);
    for (component, candidates) in predictions {
        for (_, anchor) in &candidates {
            let support: Vec<_> = candidates
                .iter()
                .filter(|(_, candidate)| {
                    transform_angle_error_degrees(*anchor, *candidate)
                        <= config.expand_angle_error_degrees
                        && transform_translation_error(*anchor, *candidate)
                            <= config.expand_translation_error
                })
                .collect();
            let strong = support
                .iter()
                .filter(|(edge_index, _)| {
                    edges[*edge_index].inliers >= config.expand_strong_inliers
                })
                .count();
            if strong >= config.expand_min_strong_support
                && (support.len() > best.1 || (support.len() == best.1 && strong > best.2))
            {
                best = (Some(component), support.len(), strong);
            }
        }
    }
    (best.0, best.1)
}

pub fn run_coverage_analyze_command(arguments: &CoverageAnalyzeArgs) -> AppResult<()> {
    let frame_paths = discover_frame_paths(&arguments.inputs)?;
    let output_dir = resolve_output_dir(&arguments.inputs, arguments.output_dir.as_deref())?;
    fs::create_dir_all(&output_dir)?;
    let frames = load_frames(
        &frame_paths,
        FeatureConfig {
            descriptor_mode: arguments.descriptor_mode.into(),
            ..FeatureConfig::default()
        },
    )?;
    write_coverage_analysis(
        &frames,
        &output_dir,
        arguments.target_pixels,
        arguments.min_spread95,
    )?;
    println!(
        "analyzed {} frame(s) into {}",
        frames.len(),
        output_dir.display()
    );
    println!(
        "wrote {}",
        output_dir.join("coverage-contact-sheet.pgm").display()
    );
    println!("wrote {}", output_dir.join("coverage-mosaic.pgm").display());
    println!(
        "wrote {}",
        output_dir.join("coverage-placements.csv").display()
    );
    println!("wrote {}", output_dir.join("coverage-report.txt").display());
    Ok(())
}

fn resolve_output_dir(inputs: &[PathBuf], explicit: Option<&Path>) -> AppResult<PathBuf> {
    if let Some(explicit) = explicit {
        return Ok(explicit.to_path_buf());
    }
    if inputs.len() == 1 && inputs[0].is_dir() {
        return Ok(inputs[0].clone());
    }
    Ok(PathBuf::from("captures/frame-stitch"))
}

fn discover_frame_paths(inputs: &[PathBuf]) -> AppResult<Vec<PathBuf>> {
    if inputs.len() == 1 && inputs[0].is_dir() {
        return discover_frames_in_dir(&inputs[0]);
    }
    let mut paths = Vec::new();
    for input in inputs {
        if input.is_dir() {
            paths.extend(discover_frames_in_dir(input)?);
        } else {
            paths.push(input.clone());
        }
    }
    paths.sort_unstable();
    if paths.is_empty() {
        return Err("no raw or PGM frames found".into());
    }
    Ok(paths)
}

fn discover_frames_in_dir(directory: &Path) -> AppResult<Vec<PathBuf>> {
    for pattern in [
        "sample-*.raw",
        "frame-*.raw",
        "*.raw",
        "sample-*.pgm",
        "frame-*.pgm",
        "*.pgm",
    ] {
        let mut matches = glob_in_dir(directory, pattern)?;
        if !matches.is_empty() {
            matches.sort_unstable();
            return Ok(matches);
        }
    }
    Err(format!("no raw or PGM frames found in {}", directory.display()).into())
}

fn glob_in_dir(directory: &Path, pattern: &str) -> AppResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let (prefix, suffix) = pattern
        .split_once('*')
        .ok_or_else(|| format!("unsupported glob pattern: {pattern}"))?;
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if name.starts_with(prefix) && name.ends_with(suffix) {
            paths.push(path);
        }
    }
    Ok(paths)
}

fn load_frames(paths: &[PathBuf], feature_config: FeatureConfig) -> AppResult<Vec<FrameInput>> {
    paths
        .iter()
        .map(|path| {
            let raw = GrayImage::load(path, FT9201_IMAGE_DIMENSIONS)?;
            let extraction = extract_features(&raw, feature_config)?;
            Ok(FrameInput {
                path: path.clone(),
                raw,
                normalized: extraction.normalized,
                gabor: extraction.gabor_masked,
                foreground: extraction.foreground,
                features: extraction.features,
                foreground_coverage: extraction.foreground_coverage,
            })
        })
        .collect()
}

fn write_frame_stitch(
    frames: &[FrameInput],
    output_dir: &Path,
    params: &StitchParams,
    image_assisted: bool,
) -> AppResult<()> {
    let patch_dir = output_dir.join("patches");
    let preprocessed_dir = output_dir.join("preprocessed");
    let descriptor_dir = output_dir.join("descriptors");
    fs::create_dir_all(&patch_dir)?;
    fs::create_dir_all(&preprocessed_dir)?;
    fs::create_dir_all(&descriptor_dir)?;
    let normalized: Vec<_> = frames
        .iter()
        .map(|frame| normalize(frame.raw.pixels(), 0.01, 0.99))
        .collect();
    let (sheet, sheet_w, sheet_h) = contact_sheet(&normalized, 5)?;
    sheet.save_pgm(output_dir.join("contact-sheet.pgm"))?;
    let pairs: Vec<_> = (0..frames.len())
        .flat_map(|first| (first + 1..frames.len()).map(move |second| (first, second)))
        .collect();
    let measurement = params.to_measurement_config();
    let mut edges: Vec<MosaicEdge> = pairs
        .into_iter()
        .map(|(first, second)| {
            if image_assisted {
                measure_mosaic_edge(
                    PatchEvidence {
                        index: first,
                        enhanced_image: &frames[first].gabor,
                        foreground: &frames[first].foreground,
                        features: &frames[first].features,
                    },
                    PatchEvidence {
                        index: second,
                        enhanced_image: &frames[second].gabor,
                        foreground: &frames[second].foreground,
                        features: &frames[second].features,
                    },
                    measurement,
                )
            } else {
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
            }
        })
        .collect();
    let acceptance_config = params.to_acceptance_config();
    apply_edge_acceptance(frames.len(), &mut edges, acceptance_config);
    write_frame_acceptance_diagnostics(
        output_dir,
        frames,
        &edges,
        &measurement,
        acceptance_config,
    )?;
    let poses = build_frame_poses(frames.len(), &edges);
    let placed: Vec<_> = poses
        .iter()
        .map(|pose| {
            pose.map(|pose| {
                (
                    pose.tx.round_ties_even() as isize,
                    pose.ty.round_ties_even() as isize,
                    pose.angle.to_degrees(),
                )
            })
        })
        .collect();
    let (mosaic, _, _) = compose_mosaic(&normalized, None, &placed)?;
    mosaic.save_pgm(output_dir.join("mosaic.pgm"))?;
    let preprocessed = frames
        .iter()
        .map(|frame| frame.normalized.clone())
        .collect::<Vec<_>>();
    let gabor = frames
        .iter()
        .map(|frame| frame.gabor.clone())
        .collect::<Vec<_>>();
    let foreground = frames
        .iter()
        .map(|frame| frame.foreground.clone())
        .collect::<Vec<_>>();
    compose_mosaic(&preprocessed, Some(&foreground), &placed)?
        .0
        .save_pgm(output_dir.join("mosaic-normalized.pgm"))?;
    compose_mosaic(&gabor, Some(&foreground), &placed)?
        .0
        .save_pgm(output_dir.join("mosaic-gabor.pgm"))?;
    write_frame_patch_assets(frames, &patch_dir, &preprocessed_dir, &descriptor_dir)?;
    write_frame_patch_corpus(output_dir, frames)?;
    write_frame_patches_csv(output_dir, frames, &poses, &edges)?;
    write_frame_pairwise_csv(output_dir, frames, &edges)?;
    write_frame_report(output_dir, frames, &poses, &edges)?;
    write_frame_stitch_report(output_dir, frames, &poses, &edges)?;
    write_frame_expansion_diagnostics(output_dir, frames, &poses, &edges)?;
    let _ = (sheet_w, sheet_h);
    Ok(())
}

fn write_coverage_analysis(
    frames: &[FrameInput],
    output_dir: &Path,
    target_pixels: usize,
    min_spread95: usize,
) -> AppResult<()> {
    let stats: Vec<_> = frames
        .iter()
        .map(|frame| frame_stats(frame.raw.pixels()))
        .collect();
    let usable_indexes: Vec<_> = stats
        .iter()
        .enumerate()
        .filter_map(|(index, stats)| (usize::from(stats.spread95) >= min_spread95).then_some(index))
        .collect();
    if usable_indexes.is_empty() {
        return Err("no usable frames after quality filtering".into());
    }

    let normalized: Vec<_> = usable_indexes
        .iter()
        .map(|index| normalize(frames[*index].raw.pixels(), 0.01, 0.99))
        .collect();
    let edges: Vec<_> = normalized
        .iter()
        .map(|image| edge_image(image, WIDTH, HEIGHT))
        .collect();
    let (sheet, _, _) = contact_sheet(&normalized, 5)?;
    sheet.save_pgm(output_dir.join("coverage-contact-sheet.pgm"))?;

    let mut placements = vec![Placement {
        order: 1,
        frame: usable_indexes[0] + 1,
        parent: None,
        score: 1.0,
        x: 0,
        y: 0,
        rotation_degrees: 0.0,
        dx: 0,
        dy: 0,
        overlap: FRAME_PIXELS,
        unique_pixels: FRAME_PIXELS,
        coverage_score: (FRAME_PIXELS as f64 * 100.0 / target_pixels as f64).min(100.0),
    }];
    let mut placed_local = vec![false; normalized.len()];
    placed_local[0] = true;
    let mut matches = vec![
        vec![
            Match {
                score: -1.0,
                dx: 0,
                dy: 0,
                angle_degrees: 0.0,
                overlap: 0,
            };
            normalized.len()
        ];
        normalized.len()
    ];
    for parent in 0..normalized.len() {
        for child in 0..normalized.len() {
            if parent != child {
                matches[parent][child] = best_match(&edges[parent], &edges[child], 4);
            }
        }
    }

    while placed_local.iter().any(|placed| !placed) {
        let mut best: Option<(Match, usize, usize, isize, isize)> = None;
        for parent_local in 0..normalized.len() {
            if !placed_local[parent_local] {
                continue;
            }
            let parent_frame = usable_indexes[parent_local] + 1;
            let parent_placement = placements
                .iter()
                .find(|placement| placement.frame == parent_frame)
                .copied()
                .unwrap();
            for child_local in 0..normalized.len() {
                if placed_local[child_local] {
                    continue;
                }
                let candidate = matches[parent_local][child_local];
                let x = parent_placement.x + candidate.dx;
                let y = parent_placement.y + candidate.dy;
                if best.is_none_or(|(current, _, _, _, _)| candidate.score > current.score) {
                    best = Some((candidate, parent_local, child_local, x, y));
                }
            }
        }
        let Some((best_match, parent_local, child_local, x, y)) = best else {
            break;
        };
        let unique_pixels = unique_area(
            &placements,
            Some((x, y, best_match.angle_degrees, child_local)),
            &normalized,
        );
        placements.push(Placement {
            order: placements.len() + 1,
            frame: usable_indexes[child_local] + 1,
            parent: Some(usable_indexes[parent_local] + 1),
            score: best_match.score,
            x,
            y,
            rotation_degrees: best_match.angle_degrees,
            dx: best_match.dx,
            dy: best_match.dy,
            overlap: best_match.overlap,
            unique_pixels,
            coverage_score: (unique_pixels as f64 * 100.0 / target_pixels as f64).min(100.0),
        });
        placed_local[child_local] = true;
    }

    let (mosaic, mosaic_w, mosaic_h, occupied_pixels) =
        compose_mosaic_with_occupied(&normalized, None, &placements)?;
    mosaic.save_pgm(output_dir.join("coverage-mosaic.pgm"))?;
    let normalized_frames = usable_indexes
        .iter()
        .map(|index| frames[*index].normalized.clone())
        .collect::<Vec<_>>();
    let gabor_frames = usable_indexes
        .iter()
        .map(|index| frames[*index].gabor.clone())
        .collect::<Vec<_>>();
    let foreground_frames = usable_indexes
        .iter()
        .map(|index| frames[*index].foreground.clone())
        .collect::<Vec<_>>();
    compose_mosaic_with_occupied(&normalized_frames, Some(&foreground_frames), &placements)?
        .0
        .save_pgm(output_dir.join("coverage-mosaic-normalized.pgm"))?;
    compose_mosaic_with_occupied(&gabor_frames, Some(&foreground_frames), &placements)?
        .0
        .save_pgm(output_dir.join("coverage-mosaic-gabor.pgm"))?;
    write_coverage_csv(output_dir, frames, &stats, &placements)?;
    let report = format!(
        "FT9201 coverage report\n\ninput_frames: {}\nusable_frames: {}\nmin_spread95: {}\ntarget_pixels: {}\nmosaic_size: {}x{}\noccupied_pixels: {}\nfinal_coverage_score: {:.1}\n\nThis mosaic is diagnostic. It uses edge-image normalized correlation over\nsmall partial fingerprint patches and should not be treated as a secure\nmatcher or proof of exact physical placement.\n",
        frames.len(),
        placements.len(),
        min_spread95,
        target_pixels,
        mosaic_w,
        mosaic_h,
        occupied_pixels,
        placements
            .last()
            .map_or(0.0, |placement| placement.coverage_score)
    );
    fs::write(output_dir.join("coverage-report.txt"), report)?;
    Ok(())
}

fn write_coverage_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    stats: &[FrameStats],
    placements: &[Placement],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,raw,usable,placement_order,parent,score,x,y,rotation_deg,dx_from_parent,dy_from_parent,overlap_pixels,unique_pixels,coverage_score,min,max,p05,p95,spread95,mean\n",
    );
    for (index, frame) in frames.iter().enumerate() {
        let placement = placements
            .iter()
            .find(|placement| placement.frame == index + 1);
        let stats = stats[index];
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            index + 1,
            csv_escape(
                frame
                    .path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or("")
            ),
            yes_no(placement.is_some()),
            placement.map_or(String::new(), |placement| placement.order.to_string()),
            placement
                .and_then(|placement| placement.parent.map(|value| value.to_string()))
                .unwrap_or_default(),
            placement
                .map(|placement| format!("{:.4}", placement.score))
                .unwrap_or_default(),
            placement
                .map(|placement| placement.x.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.y.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| format!("{:.1}", placement.rotation_degrees))
                .unwrap_or_default(),
            placement
                .map(|placement| placement.dx.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.dy.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.overlap.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.unique_pixels.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| format!("{:.1}", placement.coverage_score))
                .unwrap_or_default(),
            stats.minimum,
            stats.maximum,
            stats.p05,
            stats.p95,
            stats.spread95,
            format!("{:.2}", stats.mean),
        ));
    }
    fs::write(output_dir.join("coverage-placements.csv"), csv)?;
    Ok(())
}

fn write_frame_patch_assets(
    frames: &[FrameInput],
    patch_dir: &Path,
    preprocessed_dir: &Path,
    descriptor_dir: &Path,
) -> AppResult<()> {
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        fs::write(patch_dir.join(format!("{name}.raw")), frame.raw.pixels())?;
        frame.raw.save_pgm(patch_dir.join(format!("{name}.pgm")))?;
        frame
            .normalized
            .save_pgm(preprocessed_dir.join(format!("{name}-normalized.pgm")))?;
        frame
            .gabor
            .save_pgm(preprocessed_dir.join(format!("{name}-gabor.pgm")))?;
        frame
            .foreground
            .save_pgm(preprocessed_dir.join(format!("{name}-foreground.pgm")))?;
        write_frame_feature_visualizations(frame, &name, descriptor_dir)?;
    }
    Ok(())
}

fn write_frame_patch_corpus(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from("index,patch,source_image,raw_path\n");
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        csv.push_str(&format!(
            "{},{},{},{}\n",
            index,
            name,
            csv_escape(&frame.path.display().to_string()),
            csv_escape(&format!("patches/{name}.raw")),
        ));
    }
    fs::write(output_dir.join("patch-corpus.csv"), csv)?;
    Ok(())
}

fn build_frame_poses(node_count: usize, edges: &[MosaicEdge]) -> Vec<Option<SimilarityTransform>> {
    let mut adjacency = vec![Vec::new(); node_count];
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    for edge in accepted {
        adjacency[edge.a].push((edge.b, edge.transform_ab.inverse()));
        adjacency[edge.b].push((edge.a, edge.transform_ab));
    }
    let components = connected_components(node_count, edges);
    let mut poses = vec![None; node_count];
    let mut x_cursor = 0.0;
    for component in components
        .into_iter()
        .filter(|component| component.len() >= 2)
    {
        let anchor = *component
            .iter()
            .max_by_key(|node| adjacency[**node].len())
            .unwrap();
        poses[anchor] = Some(SimilarityTransform {
            angle: 0.0,
            tx: x_cursor,
            ty: 0.0,
        });
        let mut queue = VecDeque::from([anchor]);
        while let Some(current) = queue.pop_front() {
            for (neighbor, transform) in &adjacency[current] {
                if poses[*neighbor].is_none() {
                    poses[*neighbor] = Some(poses[current].unwrap().compose(*transform));
                    queue.push_back(*neighbor);
                }
            }
        }
        let min_x = component
            .iter()
            .filter_map(|index| poses[*index].map(|pose| pose.tx))
            .fold(f64::INFINITY, f64::min);
        let max_x = component
            .iter()
            .filter_map(|index| poses[*index].map(|pose| pose.tx + WIDTH as f64))
            .fold(f64::NEG_INFINITY, f64::max);
        let shift = x_cursor - min_x;
        for index in &component {
            if let Some(mut pose) = poses[*index] {
                pose.tx += shift;
                poses[*index] = Some(pose);
            }
        }
        x_cursor += (max_x - min_x).max(WIDTH as f64) + 16.0;
    }
    poses
}

fn frame_component_map(node_count: usize, edges: &[MosaicEdge]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let components = connected_components(node_count, edges);
    let mut ids = vec![0; node_count];
    for (component_index, component) in components.iter().enumerate() {
        for node in component {
            ids[*node] = component_index + 1;
        }
    }
    (components, ids)
}

fn write_frame_patches_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let (components, ids) = frame_component_map(frames.len(), edges);
    let mut csv = String::from(
        "patch,component_id,component_size,source_image,features,feature_cells_4x5,foreground_coverage,estimated,x,y,rotation_deg\n",
    );
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        let pose = poses[index];
        let component_id = ids[index];
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.4},{},{},{},{}\n",
            name,
            component_id,
            components[component_id.saturating_sub(1)].len(),
            csv_escape(&frame.path.display().to_string()),
            frame.features.len(),
            feature_grid_occupancy(&frame.features, WIDTH, HEIGHT, 4, 5),
            frame.foreground_coverage,
            yes_no(pose.is_some()),
            if pose.is_some() {
                format!("{:.2}", pose.unwrap().tx)
            } else {
                String::new()
            },
            if pose.is_some() {
                format!("{:.2}", pose.unwrap().ty)
            } else {
                String::new()
            },
            if pose.is_some() {
                format!("{:.2}", pose.unwrap().angle.to_degrees())
            } else {
                String::new()
            },
        ));
    }
    fs::write(output_dir.join("patches.csv"), csv)?;
    Ok(())
}

fn write_frame_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let (_, ids) = frame_component_map(frames.len(), edges);
    let mut ordered: Vec<_> = edges.iter().collect();
    ordered.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut csv = String::from(
        "a,b,evidence_kind,descriptor_geometry_accepted,descriptor_corroboration_candidate,component_id,accepted,base_accepted,relaxed_accepted,provisional,cycle_confirmed,expanded,promotion_support,inliers,distinct_hypotheses,second_best_inliers,inlier_margin,hypothesis_score_margin,orientation_rms_deg,pair_distance_rms,avg_hamming,avg_spectral,residual_rms,inlier_spread,estimated_overlap_ratio,overlap_ncc,overlap_corr,overlap_pixels,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty\n",
    );
    for edge in ordered {
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        csv.push_str(&format!(
            "{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.4},{:.2},{:.2},{:.3},{:.4},{:.4},{},{:.3},{},{},{:.2},{:.2},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            edge.evidence_kind,
            yes_no(edge.descriptor_geometry_accepted),
            yes_no(edge.descriptor_corroboration_candidate),
            component,
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.relaxed_accepted),
            yes_no(edge.provisional),
            yes_no(edge.cycle_confirmed),
            yes_no(edge.expanded),
            edge.promotion_support,
            edge.inliers,
            edge.distinct_hypotheses,
            edge.second_best_inliers,
            edge.inlier_margin,
            edge.hypothesis_score_margin,
            edge.orientation_rms_degrees,
            edge.pair_distance_rms,
            edge.average_hamming,
            edge.average_spectral,
            edge.residual_rms,
            edge.inlier_spread,
            edge.overlap_ratio,
            edge.overlap_ncc,
            edge.overlap_correlation,
            edge.overlap_pixels,
            edge.neighbor_consistency,
            edge.neighbor_hits,
            edge.neighbor_total,
            edge.geometry_score,
            edge.score,
            edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx,
            edge.transform_ab.ty,
        ));
    }
    fs::write(output_dir.join("pairwise-matches.csv"), csv)?;
    Ok(())
}

fn write_frame_report(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let components = connected_components(frames.len(), edges);
    let placed = poses.iter().filter(|pose| pose.is_some()).count();
    let mean_foreground = frames
        .iter()
        .map(|frame| frame.foreground_coverage)
        .sum::<f64>()
        / frames.len().max(1) as f64;
    let report = format!(
        "FT9201 frame stitch report\n=========================\n\nevidence_mode: {}\npatch_size: {}x{}\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\ncorroboration_candidates: {}\naccepted_edges: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\nmean_foreground_coverage: {:.4}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- patches/*.{{raw,pgm}}\n- preprocessed/*-foreground.pgm\n- preprocessed/*-normalized.pgm\n- preprocessed/*-gabor.pgm\n- descriptors/*-features.{{pgm,png}}\n- descriptors/*-descriptor-bits.{{pgm,png}}\n- descriptors/*-spectral.{{pgm,png}}\n- mosaic.pgm\n- mosaic-normalized.pgm\n- mosaic-gabor.pgm\n\nNo ground-truth patch positions are known for real captured frames, so this report omits placement error metrics.\n",
        if edges
            .first()
            .is_some_and(|edge| edge.evidence_kind == EdgeEvidenceKind::ImageAssisted)
        {
            "image-assisted-legacy"
        } else {
            "descriptor-only"
        },
        WIDTH,
        HEIGHT,
        frames.len(),
        placed,
        edges.len(),
        edges.iter().filter(|edge| edge.base_accepted).count(),
        edges
            .iter()
            .filter(|edge| edge.descriptor_corroboration_candidate)
            .count(),
        edges.iter().filter(|edge| edge.accepted).count(),
        edges.iter().filter(|edge| edge.provisional).count(),
        edges.iter().filter(|edge| edge.cycle_confirmed).count(),
        edges.iter().filter(|edge| edge.expanded).count(),
        components.len(),
        components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        components.first().map_or(0, Vec::len),
        mean_foreground,
    );
    fs::write(output_dir.join("frame-stitch-report.txt"), report)?;
    Ok(())
}

fn write_frame_stitch_report(
    output_dir: &Path,
    _frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut lines = vec![
        "FT9201 enrollment stitch report".to_owned(),
        String::new(),
        "Graph-based feature matching over captured frames.".to_owned(),
        "Accepted edges are listed in descending score order.".to_owned(),
        String::new(),
        "a b score inliers corr tx ty angle placed_a placed_b".to_owned(),
    ];
    for edge in accepted {
        lines.push(format!(
            "{} {} {:.2} {} {:.4} {:+.2} {:+.2} {:+.2} {} {}",
            frame_name(edge.a),
            frame_name(edge.b),
            edge.score,
            edge.inliers,
            edge.overlap_correlation,
            edge.transform_ab.tx,
            edge.transform_ab.ty,
            edge.transform_ab.angle.to_degrees(),
            yes_no(poses[edge.a].is_some()),
            yes_no(poses[edge.b].is_some()),
        ));
    }
    fs::write(
        output_dir.join("stitch-report.txt"),
        lines.join("\n") + "\n",
    )?;
    Ok(())
}

fn write_frame_expansion_diagnostics(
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

fn predicted_outside_pose(
    edge: &MosaicEdge,
    known: usize,
    known_pose: SimilarityTransform,
) -> Option<SimilarityTransform> {
    if edge.a == known {
        Some(known_pose.compose(edge.transform_ab.inverse()))
    } else if edge.b == known {
        Some(known_pose.compose(edge.transform_ab))
    } else {
        None
    }
}

fn best_prediction_cluster(
    predictions: &[ExpansionPrediction],
    config: EdgeAcceptanceConfig,
) -> Vec<ExpansionPrediction> {
    let mut best = Vec::new();
    for prediction in predictions {
        let cluster: Vec<_> = predictions
            .iter()
            .copied()
            .filter(|candidate| {
                angle_error_degrees(prediction.pose, candidate.pose)
                    <= config.expand_angle_error_degrees
                    && translation_error(prediction.pose, candidate.pose)
                        <= config.expand_translation_error
            })
            .collect();
        if cluster.len() > best.len() {
            best = cluster;
        }
    }
    best
}

fn cluster_score(predictions: &[ExpansionPrediction], edges: &[MosaicEdge]) -> f64 {
    predictions
        .iter()
        .map(|prediction| edges[prediction.edge_index].score)
        .sum()
}

fn mean_prediction_pose(predictions: &[ExpansionPrediction]) -> SimilarityTransform {
    if predictions.is_empty() {
        return SimilarityTransform::default();
    }
    let mean_angle = predictions
        .iter()
        .map(|prediction| prediction.pose.angle)
        .sum::<f64>()
        / predictions.len() as f64;
    let mean_tx = predictions
        .iter()
        .map(|prediction| prediction.pose.tx)
        .sum::<f64>()
        / predictions.len() as f64;
    let mean_ty = predictions
        .iter()
        .map(|prediction| prediction.pose.ty)
        .sum::<f64>()
        / predictions.len() as f64;
    SimilarityTransform {
        angle: mean_angle,
        tx: mean_tx,
        ty: mean_ty,
    }
}

fn angle_error_degrees(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    (first.angle - second.angle).abs().to_degrees()
}

fn translation_error(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    (first.tx - second.tx).hypot(first.ty - second.ty)
}

fn edge_failure_reasons(edge: &MosaicEdge, config: EdgeAcceptanceConfig) -> String {
    let mut reasons = Vec::new();
    if edge.accepted {
        return "accepted".to_owned();
    }
    if edge.inliers < config.base_min_inliers && !edge.relaxed_accepted {
        reasons.push(format!("base_inliers<{}", config.base_min_inliers));
    }
    if edge.overlap_correlation < config.base_min_correlation && !edge.relaxed_accepted {
        reasons.push(format!("base_corr<{:.2}", config.base_min_correlation));
    }
    if edge.inliers < config.expand_min_inliers {
        reasons.push(format!("expand_inliers<{}", config.expand_min_inliers));
    }
    if edge.inlier_spread < config.expand_min_spread {
        reasons.push(format!("spread<{:.1}", config.expand_min_spread));
    }
    if edge.average_hamming > config.expand_max_hamming {
        reasons.push(format!("hamming>{:.1}", config.expand_max_hamming));
    }
    if edge.average_spectral > config.expand_max_spectral {
        reasons.push(format!("spectral>{:.1}", config.expand_max_spectral));
    }
    if edge.residual_rms > config.expand_max_residual {
        reasons.push(format!("residual>{:.1}", config.expand_max_residual));
    }
    if edge.geometry_score < config.expand_min_geometry {
        reasons.push(format!("geometry<{:.1}", config.expand_min_geometry));
    }
    if edge.neighbor_consistency < config.expand_min_neighbor {
        reasons.push(format!("neighbor<{:.2}", config.expand_min_neighbor));
    }
    if edge.overlap_pixels < config.ncc_min_pixels
        && !(edge.average_hamming <= config.expand_relaxed_max_hamming
            && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
            && edge.geometry_score >= config.expand_relaxed_min_geometry
            && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor)
    {
        reasons.push(format!("ncc_pixels<{}", config.ncc_min_pixels));
    }
    if edge.overlap_correlation < config.expand_min_correlation
        && !(edge.average_hamming <= config.expand_relaxed_max_hamming
            && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
            && edge.geometry_score >= config.expand_relaxed_min_geometry
            && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor)
    {
        reasons.push(format!("expand_corr<{:.2}", config.expand_min_correlation));
    }
    if reasons.is_empty() {
        "cluster_support_or_pose".to_owned()
    } else {
        reasons.join("|")
    }
}

fn cluster_failure_reasons(
    cluster: &[ExpansionPrediction],
    edges: &[MosaicEdge],
    config: EdgeAcceptanceConfig,
) -> String {
    if cluster.is_empty() {
        return "empty_cluster".to_owned();
    }
    let strong = cluster
        .iter()
        .filter(|prediction| edges[prediction.edge_index].inliers >= config.expand_strong_inliers)
        .count();
    let relaxed_all = cluster.iter().all(|prediction| {
        let edge = &edges[prediction.edge_index];
        edge.average_hamming <= config.expand_relaxed_max_hamming
            && edge.overlap_ratio >= config.expand_relaxed_min_overlap_ratio
            && edge.geometry_score >= config.expand_relaxed_min_geometry
            && edge.neighbor_consistency >= config.expand_relaxed_min_neighbor
    });
    let mut reasons = Vec::new();
    if cluster.len() < config.expand_min_support
        && cluster.len() < config.expand_relaxed_min_support
    {
        reasons.push(format!(
            "support<{}",
            config
                .expand_min_support
                .min(config.expand_relaxed_min_support)
        ));
    }
    if strong < config.expand_min_strong_support && !relaxed_all {
        reasons.push(format!(
            "strong_support<{}",
            config.expand_min_strong_support
        ));
    }
    if reasons.is_empty() {
        "promotion_logic_or_pose_cluster".to_owned()
    } else {
        reasons.join("|")
    }
}

fn write_frame_acceptance_diagnostics(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    measurement: &EdgeMeasurementConfig,
    acceptance: EdgeAcceptanceConfig,
) -> AppResult<()> {
    // Write comprehensive edge diagnostics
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

            // Base acceptance checks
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

    let diag_text = diagnostics.join("\n");
    fs::write(output_dir.join("frame-stitch-diagnostics.txt"), &diag_text)?;
    Ok(())
}

fn frame_name(index: usize) -> String {
    frame_name_from_index(index)
}

fn frame_name_from_index(index: usize) -> String {
    format!("patch-{:03}", index + 1)
}

fn write_frame_feature_visualizations(
    frame: &FrameInput,
    name: &str,
    output: &Path,
) -> AppResult<()> {
    draw_features(&frame.raw, &frame.features)
        .save_pgm(output.join(format!("{name}-features.pgm")))?;
    save_rgb_png(
        &output.join(format!("{name}-features.png")),
        frame.raw.width(),
        frame.raw.height(),
        &draw_features_color(&frame.raw, &frame.features),
    )?;
    if frame.features.is_empty() {
        return Ok(());
    }
    let features = &frame.features[..frame.features.len().min(32)];
    let columns = features.len().clamp(1, 8);
    let rows = features.len().div_ceil(columns);
    let gap = 2;
    let bit_side = 16;
    let bit_width = columns * bit_side + (columns - 1) * gap;
    let bit_height = rows * bit_side + (rows - 1) * gap;
    let mut bit_sheet = vec![128; bit_width * bit_height];
    let mut bit_sheet_color = vec![128; bit_width * bit_height * 3];
    let spectral_width = 20;
    let spectral_height = 20;
    let sheet_width = columns * spectral_width + (columns - 1) * gap;
    let sheet_height = rows * spectral_height + (rows - 1) * gap;
    let mut spectral_sheet = vec![128; sheet_width * sheet_height];
    let mut spectral_sheet_color = vec![128; sheet_width * sheet_height * 3];
    for (index, feature) in features.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        paste_tile(
            &mut bit_sheet,
            bit_width,
            bit_side,
            bit_side,
            &descriptor_bits_pixels(feature, bit_side),
            column * (bit_side + gap),
            row * (bit_side + gap),
        );
        paste_rgb_tile(
            &mut bit_sheet_color,
            bit_width,
            bit_side,
            bit_side,
            &descriptor_bits_rgb(feature, bit_side),
            column * (bit_side + gap),
            row * (bit_side + gap),
        );
        let spectral = spectral_tile(feature);
        paste_tile(
            &mut spectral_sheet,
            sheet_width,
            spectral_width,
            spectral_height,
            &spectral,
            column * (spectral_width + gap),
            row * (spectral_height + gap),
        );
        paste_rgb_tile(
            &mut spectral_sheet_color,
            sheet_width,
            spectral_width,
            spectral_height,
            &colorize_spectral_tile(&spectral),
            column * (spectral_width + gap),
            row * (spectral_height + gap),
        );
    }
    GrayImage::new(
        finger_bio_core::ImageDimensions {
            width: bit_width,
            height: bit_height,
        },
        bit_sheet,
    )?
    .save_pgm(output.join(format!("{name}-descriptor-bits.pgm")))?;
    save_rgb_png(
        &output.join(format!("{name}-descriptor-bits.png")),
        bit_width,
        bit_height,
        &bit_sheet_color,
    )?;
    GrayImage::new(
        finger_bio_core::ImageDimensions {
            width: sheet_width,
            height: sheet_height,
        },
        spectral_sheet,
    )?
    .save_pgm(output.join(format!("{name}-spectral.pgm")))?;
    save_rgb_png(
        &output.join(format!("{name}-spectral.png")),
        sheet_width,
        sheet_height,
        &spectral_sheet_color,
    )?;
    Ok(())
}

fn draw_features(image: &GrayImage, features: &[Feature]) -> GrayImage {
    let mut pixels = image.pixels().to_vec();
    for feature in features {
        for delta_y in -1_isize..=1 {
            let y = feature.y as isize + delta_y;
            if y >= 0 && y < image.height() as isize {
                pixels[y as usize * image.width() + feature.x] = 255;
            }
        }
        for delta_x in -1_isize..=1 {
            let x = feature.x as isize + delta_x;
            if x >= 0 && x < image.width() as isize {
                pixels[feature.y * image.width() + x as usize] = 255;
            }
        }
    }
    GrayImage::new(image.dimensions(), pixels).expect("feature overlay dimensions remain valid")
}

fn draw_features_color(image: &GrayImage, features: &[Feature]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(image.pixels().len() * 3);
    for value in image.pixels() {
        pixels.extend([*value; 3]);
    }
    for feature in features {
        for delta_y in -1_isize..=1 {
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                feature.x as isize,
                feature.y as isize + delta_y,
                [255, 196, 64],
            );
        }
        for delta_x in -1_isize..=1 {
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                feature.x as isize + delta_x,
                feature.y as isize,
                [255, 196, 64],
            );
        }
    }
    pixels
}

fn set_rgb(pixels: &mut [u8], width: usize, height: usize, x: isize, y: isize, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
        let index = (y as usize * width + x as usize) * 3;
        pixels[index..index + 3].copy_from_slice(&color);
    }
}

fn descriptor_bits_pixels(feature: &Feature, side: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(side * side);
    for index in 0..side * side {
        if index >= feature.descriptor.bit_len() {
            pixels.push(128);
        } else {
            let value = feature.descriptor.bytes()[index / 8];
            pixels.push(if value & (1 << (7 - index % 8)) != 0 {
                255
            } else {
                0
            });
        }
    }
    pixels
}

fn descriptor_bits_rgb(feature: &Feature, side: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(side * side * 3);
    for index in 0..side * side {
        let color = if index >= feature.descriptor.bit_len() {
            [128, 128, 128]
        } else if feature.descriptor.bytes()[index / 8] & (1 << (7 - index % 8)) != 0 {
            [245, 158, 11]
        } else {
            [37, 99, 235]
        };
        pixels.extend(color);
    }
    pixels
}

fn spectral_tile(feature: &Feature) -> Vec<u8> {
    let mut grid = [0.0; 25];
    let mut spectral_index = 0;
    for y in 0..5 {
        for x in 0..5 {
            if x != 0 || y != 0 {
                if let Some(value) = feature.spectral.get(spectral_index) {
                    grid[y * 5 + x] = *value;
                }
                spectral_index += 1;
            }
        }
    }
    scale_grid(&grid, 5, 5, 4)
}

fn scale_grid(values: &[f64], width: usize, height: usize, scale: usize) -> Vec<u8> {
    let minimum = values.iter().copied().reduce(f64::min).unwrap_or(0.0);
    let maximum = values.iter().copied().reduce(f64::max).unwrap_or(1.0);
    let span = if maximum > minimum {
        maximum - minimum
    } else {
        1.0
    };
    let output_width = width * scale;
    let mut output = vec![128; output_width * height * scale];
    for y in 0..height {
        for x in 0..width {
            let value = clamp_visual((values[y * width + x] - minimum) * 255.0 / span);
            for output_y in 0..scale {
                for output_x in 0..scale {
                    output[(y * scale + output_y) * output_width + x * scale + output_x] = value;
                }
            }
        }
    }
    output
}

fn paste_tile(
    output: &mut [u8],
    output_width: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
) {
    for y in 0..tile_height {
        let output_start = (offset_y + y) * output_width + offset_x;
        let tile_start = y * tile_width;
        output[output_start..output_start + tile_width]
            .copy_from_slice(&tile[tile_start..tile_start + tile_width]);
    }
}

fn paste_rgb_tile(
    output: &mut [u8],
    output_width: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
) {
    for y in 0..tile_height {
        let output_start = ((offset_y + y) * output_width + offset_x) * 3;
        let tile_start = y * tile_width * 3;
        output[output_start..output_start + tile_width * 3]
            .copy_from_slice(&tile[tile_start..tile_start + tile_width * 3]);
    }
}

fn colorize_spectral_tile(tile: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(tile.len() * 3);
    for value in tile {
        output.extend(viridis_like(*value));
    }
    output
}

fn viridis_like(value: u8) -> [u8; 3] {
    let value = f64::from(value) / 255.0;
    let (start, end, fraction) = if value <= 0.5 {
        ([68.0, 1.0, 84.0], [33.0, 145.0, 140.0], value * 2.0)
    } else {
        (
            [33.0, 145.0, 140.0],
            [253.0, 231.0, 37.0],
            (value - 0.5) * 2.0,
        )
    };
    [
        (start[0] + (end[0] - start[0]) * fraction + 0.5) as u8,
        (start[1] + (end[1] - start[1]) * fraction + 0.5) as u8,
        (start[2] + (end[2] - start[2]) * fraction + 0.5) as u8,
    ]
}

fn save_rgb_png(path: &Path, width: usize, height: usize, pixels: &[u8]) -> AppResult<()> {
    image::save_buffer(
        path,
        pixels,
        width as u32,
        height as u32,
        image::ColorType::Rgb8,
    )?;
    Ok(())
}

fn clamp_visual(value: f64) -> u8 {
    if value <= 0.0 {
        0
    } else if value >= 255.0 {
        255
    } else {
        (value + 0.5) as u8
    }
}

fn frame_stats(frame: &[u8]) -> FrameStats {
    let mut ordered = frame.to_vec();
    ordered.sort_unstable();
    let p05 = percentile(&ordered, 0.05);
    let p95 = percentile(&ordered, 0.95);
    FrameStats {
        minimum: ordered[0],
        maximum: ordered[ordered.len() - 1],
        p05,
        p95,
        spread95: p95.saturating_sub(p05),
        mean: frame.iter().map(|value| f64::from(*value)).sum::<f64>() / frame.len() as f64,
    }
}

fn percentile(sorted_values: &[u8], percent: f64) -> u8 {
    let index = ((sorted_values.len() - 1) as f64 * percent).floor() as usize;
    sorted_values[index.min(sorted_values.len() - 1)]
}

fn normalize(pixels: &[u8], low_percent: f64, high_percent: f64) -> GrayImage {
    let mut ordered = pixels.to_vec();
    ordered.sort_unstable();
    let low = percentile(&ordered, low_percent);
    let high = percentile(&ordered, high_percent);
    let scaled = if high <= low {
        pixels.to_vec()
    } else {
        pixels
            .iter()
            .map(|value| {
                let scaled =
                    (i32::from(*value) - i32::from(low)) * 255 / (i32::from(high) - i32::from(low));
                scaled.clamp(0, 255) as u8
            })
            .collect()
    };
    GrayImage::new(FT9201_IMAGE_DIMENSIONS, scaled).unwrap()
}

fn edge_image(image: &GrayImage, width: usize, height: usize) -> GrayImage {
    let mut output = vec![0_u8; width * height];
    for y in 1..height - 1 {
        let row = y * width;
        for x in 1..width - 1 {
            let index = row + x;
            let gx = (i16::from(image.pixels()[index + 1]) - i16::from(image.pixels()[index - 1]))
                .unsigned_abs();
            let gy = (i16::from(image.pixels()[index + width])
                - i16::from(image.pixels()[index - width]))
            .unsigned_abs();
            output[index] = (gx + gy).min(255) as u8;
        }
    }
    GrayImage::new(FT9201_IMAGE_DIMENSIONS, output).unwrap()
}

fn rotate(image: &GrayImage, angle_degrees: f64) -> Vec<Option<u8>> {
    if angle_degrees == 0.0 {
        return image.pixels().iter().copied().map(Some).collect();
    }
    let angle = angle_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let cx = (image.width() - 1) as f64 / 2.0;
    let cy = (image.height() - 1) as f64 / 2.0;
    let mut output = vec![None; image.width() * image.height()];
    for y in 0..image.height() {
        let yy = y as f64 - cy;
        for x in 0..image.width() {
            let xx = x as f64 - cx;
            let sx = cosine * xx + sine * yy + cx;
            let sy = -sine * xx + cosine * yy + cy;
            let ix = sx.round_ties_even() as isize;
            let iy = sy.round_ties_even() as isize;
            if ix >= 0 && iy >= 0 && ix < image.width() as isize && iy < image.height() as isize {
                output[y * image.width() + x] =
                    Some(image.pixels()[iy as usize * image.width() + ix as usize]);
            }
        }
    }
    output
}

fn downsample(
    pixels: &[Option<u8>],
    width: usize,
    height: usize,
    factor: usize,
) -> (Vec<Option<u8>>, usize, usize) {
    let out_width = width / factor;
    let out_height = height / factor;
    let mut output = Vec::with_capacity(out_width * out_height);
    for out_y in 0..out_height {
        for out_x in 0..out_width {
            let mut sum = 0_usize;
            let mut count = 0_usize;
            for y in out_y * factor..(out_y + 1) * factor {
                for x in out_x * factor..(out_x + 1) * factor {
                    if let Some(value) = pixels[y * width + x] {
                        sum += usize::from(value);
                        count += 1;
                    }
                }
            }
            output.push(if count > 0 {
                Some((sum / count) as u8)
            } else {
                None
            });
        }
    }
    (output, out_width, out_height)
}

fn ncc_at(
    first: &[Option<u8>],
    second: &[Option<u8>],
    width: usize,
    height: usize,
    dx: isize,
    dy: isize,
) -> (f64, usize) {
    let mut pairs = Vec::new();
    for y in 0..height as isize {
        let second_y = y - dy;
        if second_y < 0 || second_y >= height as isize {
            continue;
        }
        for x in 0..width as isize {
            let second_x = x - dx;
            if second_x < 0 || second_x >= width as isize {
                continue;
            }
            let first_value = first[y as usize * width + x as usize];
            let second_value = second[second_y as usize * width + second_x as usize];
            if let (Some(first_value), Some(second_value)) = (first_value, second_value) {
                pairs.push((f64::from(first_value), f64::from(second_value)));
            }
        }
    }
    if pairs.len() < 40 {
        return (-1.0, pairs.len());
    }
    let pair_count = pairs.len();
    let first_mean = pairs.iter().map(|(first, _)| *first).sum::<f64>() / pair_count as f64;
    let second_mean = pairs.iter().map(|(_, second)| *second).sum::<f64>() / pair_count as f64;
    let mut numerator = 0.0;
    let mut first_denom = 0.0;
    let mut second_denom = 0.0;
    for (first, second) in &pairs {
        let first_centered = *first - first_mean;
        let second_centered = *second - second_mean;
        numerator += first_centered * second_centered;
        first_denom += first_centered * first_centered;
        second_denom += second_centered * second_centered;
    }
    if first_denom <= 0.0 || second_denom <= 0.0 {
        return (-1.0, pair_count);
    }
    (numerator / (first_denom * second_denom).sqrt(), pair_count)
}

fn best_match(first: &GrayImage, second: &GrayImage, factor: usize) -> Match {
    let first_pixels: Vec<_> = first.pixels().iter().copied().map(Some).collect();
    let (first_ds, ds_width, ds_height) = downsample(&first_pixels, WIDTH, HEIGHT, factor);
    let mut best = Match {
        score: -1.0,
        dx: 0,
        dy: 0,
        angle_degrees: 0.0,
        overlap: 0,
    };
    for angle in [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0] {
        let rotated = rotate(second, angle);
        let (second_ds, _, _) = downsample(&rotated, WIDTH, HEIGHT, factor);
        for dy in (-((ds_height as isize) - 8))..=(ds_height as isize - 7) {
            for dx in (-((ds_width as isize) - 8))..=(ds_width as isize - 7) {
                let (score, overlap) = ncc_at(&first_ds, &second_ds, ds_width, ds_height, dx, dy);
                if score > best.score {
                    best = Match {
                        score,
                        dx: dx * factor as isize,
                        dy: dy * factor as isize,
                        angle_degrees: angle,
                        overlap: overlap * factor * factor,
                    };
                }
            }
        }
    }
    best
}

fn contact_sheet(frames: &[GrayImage], columns: usize) -> AppResult<(GrayImage, usize, usize)> {
    let padding = 4;
    let rows = frames.len().div_ceil(columns);
    let out_width = columns * WIDTH + (columns + 1) * padding;
    let out_height = rows * HEIGHT + (rows + 1) * padding;
    let mut output = vec![255_u8; out_width * out_height];
    for (index, frame) in frames.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        let x0 = padding + column * (WIDTH + padding);
        let y0 = padding + row * (HEIGHT + padding);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                output[(y0 + y) * out_width + x0 + x] = frame.pixels()[y * WIDTH + x];
            }
        }
    }
    Ok((
        GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: out_width,
                height: out_height,
            },
            output,
        )?,
        out_width,
        out_height,
    ))
}

fn compose_mosaic(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    placements: &[Option<(isize, isize, f64)>],
) -> AppResult<(GrayImage, usize, usize)> {
    let mut used = Vec::new();
    for (index, placement) in placements.iter().enumerate() {
        if let Some((x, y, angle)) = placement {
            used.push((index, *x, *y, *angle));
        }
    }
    let (mosaic, width, height, _) = compose_used_mosaic(frames, foregrounds, &used)?;
    Ok((mosaic, width, height))
}

fn compose_mosaic_with_occupied(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    placements: &[Placement],
) -> AppResult<(GrayImage, usize, usize, usize)> {
    let used: Vec<_> = placements
        .iter()
        .map(|placement| {
            (
                placement.frame - 1,
                placement.x,
                placement.y,
                placement.rotation_degrees,
            )
        })
        .collect();
    compose_used_mosaic(frames, foregrounds, &used)
}

fn compose_used_mosaic(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    used: &[(usize, isize, isize, f64)],
) -> AppResult<(GrayImage, usize, usize, usize)> {
    let mut corners = Vec::new();
    let mut rotated = Vec::new();
    for (index, x0, y0, angle) in used {
        let frame = &frames[*index];
        let frame_width = frame.width();
        let frame_height = frame.height();
        let image = rotate(frame, *angle);
        let foreground = foregrounds.map(|foregrounds| rotate(&foregrounds[*index], *angle));
        rotated.push((*index, image, foreground, frame_width, frame_height));
        corners.push((*x0, *y0));
        corners.push((*x0 + frame_width as isize, *y0 + frame_height as isize));
    }
    if corners.is_empty() {
        let image = GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: 1,
                height: 1,
            },
            vec![255],
        )?;
        return Ok((image, 1, 1, 0));
    }
    let min_x = corners.iter().map(|(x, _)| *x).min().unwrap();
    let min_y = corners.iter().map(|(_, y)| *y).min().unwrap();
    let max_x = corners.iter().map(|(x, _)| *x).max().unwrap();
    let max_y = corners.iter().map(|(_, y)| *y).max().unwrap();
    let out_width = (max_x - min_x) as usize;
    let out_height = (max_y - min_y) as usize;
    let mut pixels = vec![255_u8; out_width * out_height];
    let mut support = vec![-1_i16; out_width * out_height];
    for ((_, x0, y0, _), (_, image, foreground, frame_width, frame_height)) in
        used.iter().zip(rotated.iter())
    {
        for y in 0..*frame_height {
            for x in 0..*frame_width {
                let Some(value) = image[y * frame_width + x] else {
                    continue;
                };
                let ox = (*x0 - min_x) as usize + x;
                let oy = (*y0 - min_y) as usize + y;
                let index = oy * out_width + ox;
                let candidate_support = foreground
                    .as_ref()
                    .and_then(|mask| mask[y * frame_width + x])
                    .map(i16::from)
                    .unwrap_or(1);
                if candidate_support > support[index] {
                    support[index] = candidate_support;
                    pixels[index] = value;
                }
            }
        }
    }
    let occupied = support.iter().filter(|value| **value >= 0).count();
    Ok((
        GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: out_width,
                height: out_height,
            },
            pixels,
        )?,
        out_width,
        out_height,
        occupied,
    ))
}

fn unique_area(
    placements: &[Placement],
    candidate: Option<(isize, isize, f64, usize)>,
    frames: &[GrayImage],
) -> usize {
    let mut occupied = std::collections::HashSet::new();
    for placement in placements {
        let mask = rotate(&frames[placement.frame - 1], placement.rotation_degrees);
        mark_mask(
            &mut occupied,
            placement.x,
            placement.y,
            &mask,
            frames[placement.frame - 1].width(),
        );
    }
    if let Some((x, y, angle, index)) = candidate {
        let mask = rotate(&frames[index], angle);
        mark_mask(&mut occupied, x, y, &mask, frames[index].width());
    }
    occupied.len()
}

fn mark_mask(
    occupied: &mut std::collections::HashSet<(isize, isize)>,
    x0: isize,
    y0: isize,
    mask: &[Option<u8>],
    width: usize,
) {
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if mask[y * width + x].is_some() {
                occupied.insert((x0 + x as isize, y0 + y as isize));
            }
        }
    }
}

fn csv_escape(value: &str) -> String {
    if value.contains([',', '"', '\n']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

fn feature_grid_occupancy(
    features: &[Feature],
    width: usize,
    height: usize,
    columns: usize,
    rows: usize,
) -> usize {
    coordinate_grid_occupancy(
        features.iter().map(|feature| (feature.x, feature.y)),
        width,
        height,
        columns,
        rows,
    )
}

fn coordinate_grid_occupancy(
    coordinates: impl IntoIterator<Item = (usize, usize)>,
    width: usize,
    height: usize,
    columns: usize,
    rows: usize,
) -> usize {
    let mut occupied = vec![false; columns * rows];
    for (x, y) in coordinates {
        if x < width && y < height {
            let column = (x * columns / width).min(columns - 1);
            let row = (y * rows / height).min(rows - 1);
            occupied[row * columns + column] = true;
        }
    }
    occupied.into_iter().filter(|value| *value).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discover_frames_prefers_numbered_raw_frames() {
        let tempdir =
            std::env::temp_dir().join(format!("finger-bio-frames-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tempdir);
        fs::create_dir_all(&tempdir).unwrap();
        fs::write(tempdir.join("frame-002.raw"), vec![0; FRAME_PIXELS]).unwrap();
        fs::write(tempdir.join("frame-001.raw"), vec![0; FRAME_PIXELS]).unwrap();
        fs::write(tempdir.join("image.pgm"), b"P5\n64 80\n255\n").unwrap();

        let paths = discover_frames_in_dir(&tempdir).unwrap();

        assert_eq!(
            paths
                .iter()
                .map(|path| path.file_name().unwrap().to_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["frame-001.raw", "frame-002.raw"]
        );
        fs::remove_dir_all(tempdir).unwrap();
    }

    #[test]
    fn frame_stats_reports_spread95() {
        let mut pixels = vec![10; FRAME_PIXELS];
        pixels[0] = 0;
        pixels[FRAME_PIXELS - 1] = 250;
        let stats = frame_stats(&pixels);
        assert_eq!(stats.minimum, 0);
        assert_eq!(stats.maximum, 250);
        assert_eq!(stats.p05, 10);
        assert_eq!(stats.p95, 10);
        assert_eq!(stats.spread95, 0);
    }

    #[test]
    fn feature_grid_occupancy_counts_spatial_cells_not_features() {
        assert_eq!(
            coordinate_grid_occupancy([(1, 1), (2, 2), (20, 1), (63, 79)], 64, 80, 4, 5),
            3
        );
    }

    #[test]
    fn verification_policy_requires_descriptor_and_geometry_evidence() {
        assert!(verification_metrics_accept(
            3, 10.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(verification_metrics_accept(
            5, 32.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(verification_metrics_accept(
            4, 14.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(!verification_metrics_accept(
            3, 10.0, 4.0, 6.0, 8.0, 0.24, 40.0
        ));
        assert!(!verification_metrics_accept(
            3, 11.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(!verification_metrics_accept(
            4, 17.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(!verification_metrics_accept(
            4, 15.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
    }

    #[test]
    fn profile_witness_is_strong_and_bounded() {
        assert!(verification_profile_metrics_accept(
            5, 16.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(!verification_profile_metrics_accept(
            4, 16.0, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
        assert!(!verification_profile_metrics_accept(
            5, 16.01, 4.0, 6.0, 8.0, 0.25, 40.0
        ));
    }

    #[test]
    fn bounded_template_selection_keeps_supported_frames_first() {
        assert_eq!(
            bound_template_indexes(vec![2, 0], vec![3, 1], 3),
            vec![0, 2, 3]
        );
    }

    #[test]
    fn descriptor_rarity_decreases_with_frame_frequency() {
        assert!(descriptor_rarity_weight(20, 0) > descriptor_rarity_weight(20, 4));
        assert!(descriptor_rarity_weight(20, 4) > descriptor_rarity_weight(20, 19));
    }
}
