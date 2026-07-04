#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};

use crate::stitch::StitchParams;
use finger_bio_core::{
    DescriptorEvidence, DescriptorMode, EdgeAcceptanceConfig, EdgeEvidenceKind,
    EdgeMeasurementConfig, FT9201_IMAGE_DIMENSIONS, Feature, FeatureConfig, ForegroundConfig,
    GrayImage, MatchConfig, MosaicEdge, PatchEvidence, RansacHypothesis, RidgeEndpointClass,
    RidgeTopologyEndpoint, RidgeTopologyEvent, RidgeTopologyKind, SimilarityTransform,
    SoftTopologyEvent, SoftTopologyKind, TopologyJunctionRejection,
    TopologyJunctionRejectionReason, TopologyPolarity, apply_edge_acceptance, axial_angle_delta,
    connected_components, edge_geometry_score, extract_features, feature_spread, match_features,
    measure_descriptor_edge, measure_mosaic_edge, neighbor_consistency, patch_overlap_ratio,
    ransac_similarity, spectral_distance, transform_angle_error_degrees,
    transform_translation_error,
};

type AppError = Box<dyn Error + Send + Sync>;
type AppResult<T> = Result<T, AppError>;

const WIDTH: usize = FT9201_IMAGE_DIMENSIONS.width;
const HEIGHT: usize = FT9201_IMAGE_DIMENSIONS.height;
const FRAME_PIXELS: usize = WIDTH * HEIGHT;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_MATCHES: usize = 2;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_BIFURCATIONS: usize = 1;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_WEIGHTED_SUPPORT: f64 = 0.75;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_POSITION_ERROR: f64 = 3.5;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_DIRECTION_ERROR_DEGREES: f64 = 12.0;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_DESCRIPTOR_DISTANCE_DEGREES: f64 = 15.0;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_INLIERS: usize = 4;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_HAMMING: f64 = 32.0;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_RESIDUAL: f64 = 4.0;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_SPREAD: f64 = 8.0;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_GEOMETRY: f64 = 40.0;
const TOPOLOGY_ANCHOR_PROMOTE_MIN_NEIGHBOR: f64 = 0.25;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_ORIENTATION_RMS_DEGREES: f64 = 6.0;
const TOPOLOGY_ANCHOR_PROMOTE_MAX_PAIR_DISTANCE_RMS: f64 = 1.5;
const FRAME_STITCH_MOSAIC_RENDER_SCALE: usize = 4;
const TOPOLOGY_ANCHOR_DESCRIPTOR_SPACING: f64 = 8.0;
const TOPOLOGY_ANCHOR_DESCRIPTOR_RADIUS: f64 = 96.0;
const TOPOLOGY_ANCHOR_COMBINED_SUPPORT_WEIGHT: f64 = 3.0;
const COMBINED_TOPOLOGY_PROMOTE_MIN_COMBINED_SUPPORT: f64 = 4.0;
const COMBINED_TOPOLOGY_PROMOTE_MIN_ANCHOR_SUPPORT: f64 = 0.15;
const COMBINED_TOPOLOGY_PROMOTE_MIN_HARD_SUPPORT: usize = 2;
const COMBINED_TOPOLOGY_PROMOTE_MAX_HAMMING: f64 = 40.0;
const COMBINED_TOPOLOGY_PROMOTE_MAX_RESIDUAL: f64 = 8.0;
const COMBINED_TOPOLOGY_PROMOTE_MAX_ORIENTATION_RMS_DEGREES: f64 = 12.0;
const COMBINED_TOPOLOGY_PROMOTE_MAX_PAIR_DISTANCE_RMS: f64 = 4.0;
const COMBINED_TOPOLOGY_PROMOTE_MIN_INLIERS: usize = 2;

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

fn topology_polarity_name(value: TopologyPolarity) -> &'static str {
    match value {
        TopologyPolarity::DarkLines => "dark-lines",
        TopologyPolarity::BrightLines => "bright-lines",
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
    /// Use the original dark-line topology polarity instead of the default
    /// inverted/bright-line topology polarity.
    #[arg(long)]
    invert_topology_polarity: bool,
    /// Legacy mode: allow enhanced frame pixels to validate descriptor matches.
    #[arg(long)]
    image_assisted: bool,
    /// Experimental: allow combined hard-topology plus anchored ridge-flow
    /// support to promote otherwise rejected descriptor-only edges.
    #[arg(long)]
    enable_combined_topology_promotion: bool,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    params: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct TopologyEvalArgs {
    /// Capture directories or explicit raw/PGM frame paths.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Coordinate-based topology expectations CSV.
    #[arg(long)]
    expectations: PathBuf,
    /// Directory for topology-eval.csv and topology-eval-report.txt.
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, value_enum, default_value_t = FrameDescriptorChoice::Hybrid)]
    descriptor_mode: FrameDescriptorChoice,
    /// Maximum keypoints retained per frame. Topology extraction is still run
    /// even when descriptor matching is not evaluated.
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
    /// Use the original dark-line topology polarity instead of the default
    /// inverted/bright-line topology polarity.
    #[arg(long)]
    invert_topology_polarity: bool,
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
    topology_gabor: GrayImage,
    foreground: GrayImage,
    features: Vec<Feature>,
    topology_binary: GrayImage,
    topology_uncertainty: GrayImage,
    topology_skeleton: GrayImage,
    topology_junction_candidates: Vec<RidgeTopologyEvent>,
    topology_junction_rejections: Vec<TopologyJunctionRejection>,
    topology_trace_mask: GrayImage,
    topology_trace_junction_candidates: Vec<RidgeTopologyEvent>,
    topology_endpoints: Vec<RidgeTopologyEndpoint>,
    topology_soft: Vec<SoftTopologyEvent>,
    topology: Vec<RidgeTopologyEvent>,
    topology_orientation: Vec<f64>,
    topology_coherence: Vec<f64>,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TopologyAnchorKind {
    Ending,
    Bifurcation,
}

#[derive(Clone, Debug)]
struct TopologyAnchorDescriptor {
    frame: usize,
    anchor_index: usize,
    kind: TopologyAnchorKind,
    x: f64,
    y: f64,
    reference_direction: f64,
    confidence: f64,
    branch_directions: Vec<f64>,
    cells: Vec<RidgeFlowCell>,
}

#[derive(Clone, Copy, Debug)]
struct RidgeFlowCell {
    dx: f64,
    dy: f64,
    relative_orientation: f64,
    coherence: f64,
    valid: bool,
}

#[derive(Clone, Debug, Default)]
struct AnchorDescriptorSupport {
    matches: Vec<AnchorDescriptorMatch>,
    mean_position_error: f64,
    mean_direction_error_degrees: f64,
    mean_descriptor_distance_degrees: f64,
    weighted_support: f64,
}

#[derive(Clone, Debug)]
struct AnchorDescriptorMatch {
    first: usize,
    second: usize,
    position_error: f64,
    direction_error_degrees: f64,
    descriptor_distance_degrees: f64,
    shared_cells: usize,
    score: f64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct TopologyHypothesisStats {
    topology_support: usize,
    topology_weighted_support: usize,
    topology_combined_weighted_support: f64,
    ending_support: usize,
    bifurcation_support: usize,
    gap_support: usize,
    ordinary_endpoint_support: usize,
    border_endpoint_matches: usize,
    uncertain_endpoint_matches: usize,
    mean_topology_error: f64,
    mean_endpoint_position_error: f64,
    mean_endpoint_direction_error_degrees: f64,
    anchor_descriptor_matches: usize,
    anchor_descriptor_weighted_support: f64,
    mean_anchor_descriptor_position_error: f64,
    mean_anchor_descriptor_direction_error_degrees: f64,
    mean_anchor_descriptor_distance_degrees: f64,
}

#[derive(Clone, Debug)]
struct TopologyPromotionCandidate {
    transform: SimilarityTransform,
    stats: TopologyHypothesisStats,
    inliers: usize,
    average_hamming: f64,
    average_spectral: f64,
    residual_rms: f64,
    inlier_spread: f64,
    orientation_rms_degrees: f64,
    pair_distance_rms: f64,
    overlap_ratio: f64,
    neighbor_consistency: f64,
    neighbor_hits: usize,
    neighbor_total: usize,
    geometry_score: f64,
    score: f64,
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

pub fn run_frame_stitch_command(arguments: &FrameStitchArgs) -> AppResult<()> {
    let frame_paths = discover_frame_paths(&arguments.inputs)?;
    let output_dir = resolve_output_dir(&arguments.inputs, arguments.output_dir.as_deref())?;
    fs::create_dir_all(&output_dir)?;
    let topology_polarity = if arguments.invert_topology_polarity {
        TopologyPolarity::DarkLines
    } else {
        TopologyPolarity::BrightLines
    };
    let frames = load_frames(
        &frame_paths,
        FeatureConfig {
            max_features: arguments.max_features,
            min_response_percentile: arguments.min_response_pct,
            min_coherence: arguments.min_coherence,
            nonmax_radius: arguments.nonmax_radius,
            descriptor_mode: arguments.descriptor_mode.into(),
            topology_polarity,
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
    write_frame_stitch(
        &frames,
        &output_dir,
        &params,
        arguments.image_assisted,
        arguments.enable_combined_topology_promotion,
        topology_polarity,
    )?;
    println!(
        "stitched {} frame(s) into {}",
        frames.len(),
        output_dir.display()
    );
    println!("wrote {}", output_dir.join("contact-sheet.pgm").display());
    println!("wrote {}", output_dir.join("mosaic.pgm").display());
    println!("wrote {}", output_dir.join("mosaic-layers.tiff").display());
    println!("wrote {}", output_dir.join("stitch-report.txt").display());
    Ok(())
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
        FeatureConfig {
            max_features: arguments.max_features,
            min_response_percentile: arguments.min_response_pct,
            min_coherence: arguments.min_coherence,
            nonmax_radius: arguments.nonmax_radius,
            descriptor_mode: arguments.descriptor_mode.into(),
            topology_polarity,
            foreground: ForegroundConfig {
                ridge_filter: arguments.ridge_foreground,
                ..ForegroundConfig::default()
            },
            ..FeatureConfig::default()
        },
    )?;
    let results = evaluate_topology_expectations(&frames, &expectations);
    write_topology_eval_outputs(
        &arguments.output_dir,
        &arguments.expectations,
        &frame_paths,
        topology_polarity,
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

fn read_topology_expectations(path: &Path) -> AppResult<Vec<TopologyExpectation>> {
    let contents = fs::read_to_string(path)?;
    let mut expectations = Vec::new();
    for (line_index, raw_line) in contents.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line_index == 0 && line.starts_with("case_id,") {
            continue;
        }
        let fields = split_simple_csv_line(line);
        if fields.len() < 7 {
            return Err(format!(
                "{}:{} expected at least 7 CSV fields, got {}",
                path.display(),
                line_index + 1,
                fields.len()
            )
            .into());
        }
        expectations.push(TopologyExpectation {
            case_id: fields[0].clone(),
            frame: fields[1].clone(),
            kind: parse_topology_kind(&fields[2]).map_err(|message| {
                format!(
                    "{}:{} invalid kind: {message}",
                    path.display(),
                    line_index + 1
                )
            })?,
            x: fields[3].parse().map_err(|error| {
                format!(
                    "{}:{} invalid x coordinate: {error}",
                    path.display(),
                    line_index + 1
                )
            })?,
            y: fields[4].parse().map_err(|error| {
                format!(
                    "{}:{} invalid y coordinate: {error}",
                    path.display(),
                    line_index + 1
                )
            })?,
            tolerance: fields[5].parse().map_err(|error| {
                format!(
                    "{}:{} invalid tolerance: {error}",
                    path.display(),
                    line_index + 1
                )
            })?,
            expected: parse_topology_expected_status(&fields[6]).map_err(|message| {
                format!(
                    "{}:{} invalid expected status: {message}",
                    path.display(),
                    line_index + 1
                )
            })?,
            notes: fields.get(7).cloned().unwrap_or_default(),
        });
    }
    Ok(expectations)
}

fn split_simple_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut chars = line.chars().peekable();
    let mut quoted = false;
    while let Some(character) = chars.next() {
        match character {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                field.push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => {
                fields.push(field.trim().to_owned());
                field.clear();
            }
            _ => field.push(character),
        }
    }
    fields.push(field.trim().to_owned());
    fields
}

fn parse_topology_kind(value: &str) -> Result<RidgeTopologyKind, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "ending" | "endpoint" => Ok(RidgeTopologyKind::Ending),
        "bifurcation" | "junction" | "branch" => Ok(RidgeTopologyKind::Bifurcation),
        "gap" => Ok(RidgeTopologyKind::Gap),
        other => Err(format!("{other:?}; expected ending, bifurcation, or gap")),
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
) -> Vec<TopologyEvalResult> {
    expectations
        .iter()
        .cloned()
        .map(|expectation| evaluate_topology_expectation(frames, expectation))
        .collect()
}

fn evaluate_topology_expectation(
    frames: &[FrameInput],
    expectation: TopologyExpectation,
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
    let hard_distances = frame
        .topology
        .iter()
        .filter(|event| event.kind == expectation.kind)
        .map(|event| point_distance(event.x, event.y, expectation.x, expectation.y))
        .collect::<Vec<_>>();
    let endpoint_distances = if expectation.kind == RidgeTopologyKind::Ending {
        frame
            .topology_endpoints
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
    let soft_distances = frame
        .topology_soft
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
            | (
                SoftTopologyKind::BranchAnomaly,
                RidgeTopologyKind::Bifurcation
            )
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
    results: &[TopologyEvalResult],
) -> AppResult<()> {
    write_topology_eval_csv(output_dir, results)?;
    write_topology_eval_report(
        output_dir,
        expectations_path,
        frame_paths,
        topology_polarity,
        results,
    )?;
    Ok(())
}

fn write_topology_eval_csv(output_dir: &Path, results: &[TopologyEvalResult]) -> AppResult<()> {
    let mut csv = String::from(
        "case_id,frame,kind,x,y,tolerance,expected,passed,hard_matches,endpoint_matches,rejection_matches,soft_matches,nearest_hard_distance,nearest_endpoint_distance,nearest_rejection_distance,nearest_soft_distance,endpoint_match_classes,failure,notes\n",
    );
    for result in results {
        let expectation = &result.expectation;
        csv.push_str(&format!(
            "{},{},{},{:.1},{:.1},{:.1},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_escape(&expectation.case_id),
            csv_escape(&expectation.frame),
            topology_kind_name(expectation.kind),
            expectation.x,
            expectation.y,
            expectation.tolerance,
            topology_expected_status_name(expectation.expected),
            yes_no(result.passed),
            result.hard_matches,
            result.endpoint_matches,
            result.rejection_matches,
            result.soft_matches,
            format_optional_distance(result.nearest_hard_distance),
            format_optional_distance(result.nearest_endpoint_distance),
            format_optional_distance(result.nearest_rejection_distance),
            format_optional_distance(result.nearest_soft_distance),
            csv_escape(&result.endpoint_match_classes),
            csv_escape(&result.failure),
            csv_escape(&expectation.notes),
        ));
    }
    fs::write(output_dir.join("topology-eval.csv"), csv)?;
    Ok(())
}

fn write_topology_eval_report(
    output_dir: &Path,
    expectations_path: &Path,
    frame_paths: &[PathBuf],
    topology_polarity: TopologyPolarity,
    results: &[TopologyEvalResult],
) -> AppResult<()> {
    let failures = results.iter().filter(|result| !result.passed).count();
    let mut report = format!(
        "Topology regression report\n==========================\n\nexpectations: {}\ntopology_polarity: {}\nframes: {}\nexpectations_evaluated: {}\npassed: {}\nfailed: {}\n\noutputs:\n- topology-eval.csv\n- topology-eval-report.txt\n",
        expectations_path.display(),
        topology_polarity_name(topology_polarity),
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
                topology_gabor: extraction.gabor,
                foreground: extraction.foreground,
                features: extraction.features,
                topology_binary: extraction.topology_binary,
                topology_uncertainty: extraction.topology_uncertainty,
                topology_skeleton: extraction.topology_skeleton,
                topology_junction_candidates: extraction.topology_junction_candidates,
                topology_junction_rejections: extraction.topology_junction_rejections,
                topology_trace_mask: extraction.topology_trace_mask,
                topology_trace_junction_candidates: extraction.topology_trace_junction_candidates,
                topology_endpoints: extraction.topology_endpoints,
                topology_soft: extraction.topology_soft,
                topology: extraction.topology,
                topology_orientation: extraction.topology_orientation,
                topology_coherence: extraction.topology_coherence,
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
    enable_combined_topology_promotion: bool,
    topology_polarity: TopologyPolarity,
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
    apply_topology_anchor_corroboration(frames, &mut edges);
    if enable_combined_topology_promotion {
        apply_combined_topology_promotion(frames, &mut edges, measurement);
    }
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
    write_layered_mosaic_tiff(&output_dir.join("mosaic-layers.tiff"), &normalized, &placed)?;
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
    write_frame_topology_csv(output_dir, frames)?;
    write_frame_topology_endpoint_csv(output_dir, frames)?;
    write_frame_soft_topology_csv(output_dir, frames)?;
    write_frame_topology_junction_csv(output_dir, frames)?;
    write_frame_topology_rejection_csv(output_dir, frames)?;
    write_frame_topology_trace_junction_csv(output_dir, frames)?;
    write_frame_topology_anchor_descriptor_csv(output_dir, frames)?;
    write_frame_topology_anchor_pairwise_csv(output_dir, frames, &edges)?;
    write_frame_topology_pairwise_csv(output_dir, frames, &edges)?;
    write_frame_topology_comparison_report(output_dir, frames, &edges)?;
    write_frame_hypothesis_csv(
        output_dir,
        frames,
        &edges,
        measurement.matching,
        measurement,
    )?;
    write_frame_topology_hypothesis_summary_csv(
        output_dir,
        frames,
        &edges,
        measurement.matching,
        measurement,
    )?;
    write_frame_report(output_dir, frames, &poses, &edges, topology_polarity)?;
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
    let mut galleries = Vec::with_capacity(frames.len());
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
        galleries.push(write_frame_feature_visualizations(
            frame,
            &name,
            descriptor_dir,
        )?);
    }
    write_descriptor_index_markdown(descriptor_dir, &galleries)?;
    write_descriptor_flow_markdown(descriptor_dir, &galleries)?;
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

fn write_frame_topology_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from(
        "frame,event_index,kind,x,y,other_x,other_y,confidence,boundary_distance,directions_deg,gap_length\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{},{},{:.3},{:.2},{},{}\n",
                frame_name(frame_index),
                event_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event.confidence,
                event.boundary_distance,
                directions,
                event
                    .gap_length
                    .map_or_else(String::new, |value| format!("{value:.2}")),
            ));
        }
    }
    fs::write(output_dir.join("topology-events.csv"), csv)?;
    Ok(())
}

fn write_frame_topology_endpoint_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from("frame,endpoint_index,class,x,y,outward_direction_deg,confidence\n");
    for (frame_index, frame) in frames.iter().enumerate() {
        for (endpoint_index, endpoint) in frame.topology_endpoints.iter().enumerate() {
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.1},{:.3}\n",
                frame_name(frame_index),
                endpoint_index,
                endpoint_class_name(endpoint.class),
                endpoint.x,
                endpoint.y,
                endpoint.outward_direction.to_degrees(),
                endpoint.confidence,
            ));
        }
    }
    fs::write(output_dir.join("topology-endpoints.csv"), csv)?;
    Ok(())
}

fn write_frame_soft_topology_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from(
        "frame,event_index,kind,x,y,other_x,other_y,confidence,directions_deg,length,uncertainty_fraction\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology_soft.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{},{},{:.3},{},{:.2},{:.3}\n",
                frame_name(frame_index),
                event_index,
                soft_topology_kind_name(event.kind),
                event.x,
                event.y,
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event.confidence,
                directions,
                event.length,
                event.uncertainty_fraction,
            ));
        }
    }
    fs::write(output_dir.join("topology-soft.csv"), csv)?;
    Ok(())
}

fn endpoint_class_name(class: RidgeEndpointClass) -> &'static str {
    match class {
        RidgeEndpointClass::Ordinary => "ordinary",
        RidgeEndpointClass::BorderTruncated => "border_truncated",
        RidgeEndpointClass::UncertaintyTruncated => "uncertainty_truncated",
    }
}

fn soft_topology_kind_name(kind: SoftTopologyKind) -> &'static str {
    match kind {
        SoftTopologyKind::Continuation => "continuation",
        SoftTopologyKind::Junction => "junction",
        SoftTopologyKind::BranchAnomaly => "branch_anomaly",
    }
}

fn write_frame_topology_junction_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from(
        "frame,candidate_index,kind,x,y,confidence,boundary_distance,directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_junction_candidates.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.3},{:.2},{}\n",
                frame_name(frame_index),
                candidate_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event.confidence,
                event.boundary_distance,
                directions,
            ));
        }
    }
    fs::write(output_dir.join("topology-junctions.csv"), csv)?;
    Ok(())
}

fn write_frame_topology_rejection_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut csv = String::from(
        "frame,rejection_index,reason,seed_x,seed_y,anchor_x,anchor_y,confidence,foreground_confidence,boundary_distance,raw_branch_count,sustained_branch_count,raw_branch_lengths,raw_branch_directions_deg,sustained_branch_lengths,sustained_branch_directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (rejection_index, rejection) in frame.topology_junction_rejections.iter().enumerate() {
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.1},{:.1},{:.3},{:.3},{:.2},{},{},{},{},{},{}\n",
                frame_name(frame_index),
                rejection_index,
                topology_junction_rejection_reason_name(rejection.reason),
                rejection.seed_x,
                rejection.seed_y,
                rejection.x,
                rejection.y,
                rejection.confidence,
                rejection.foreground_confidence,
                rejection.boundary_distance,
                rejection.raw_branch_count,
                rejection.sustained_branch_count,
                format_float_list(&rejection.raw_branch_lengths),
                format_angle_list(&rejection.raw_branch_directions),
                format_float_list(&rejection.sustained_branch_lengths),
                format_angle_list(&rejection.sustained_branch_directions),
            ));
        }
    }
    fs::write(output_dir.join("topology-rejections.csv"), csv)?;
    Ok(())
}

fn write_frame_topology_trace_junction_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,candidate_index,kind,x,y,confidence,boundary_distance,directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_trace_junction_candidates.iter().enumerate()
        {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.3},{:.2},{}\n",
                frame_name(frame_index),
                candidate_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event.confidence,
                event.boundary_distance,
                directions,
            ));
        }
    }
    fs::write(output_dir.join("topology-trace-junctions.csv"), csv)?;
    Ok(())
}

fn write_frame_topology_anchor_descriptor_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let descriptors = topology_anchor_descriptors(frames);
    let mut csv = String::from(
        "frame,anchor_index,kind,x,y,reference_direction_deg,confidence,branch_directions_deg,valid_cells,mean_coherence,cells_dx,cells_dy,cells_relative_orientation_deg,cells_coherence,cells_valid\n",
    );
    for descriptor in &descriptors {
        let valid_cells = descriptor.cells.iter().filter(|cell| cell.valid).count();
        let mean_coherence = descriptor
            .cells
            .iter()
            .filter(|cell| cell.valid)
            .map(|cell| cell.coherence)
            .sum::<f64>()
            / valid_cells.max(1) as f64;
        csv.push_str(&format!(
            "{},{},{},{:.1},{:.1},{:.1},{:.3},{},{},{:.3},{},{},{},{},{}\n",
            frame_name(descriptor.frame),
            descriptor.anchor_index,
            topology_anchor_kind_name(descriptor.kind),
            descriptor.x,
            descriptor.y,
            descriptor.reference_direction.to_degrees(),
            descriptor.confidence,
            format_angle_list(&descriptor.branch_directions),
            valid_cells,
            mean_coherence,
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dx)
                    .collect::<Vec<_>>()
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dy)
                    .collect::<Vec<_>>()
            ),
            format_angle_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.relative_orientation)
                    .collect::<Vec<_>>()
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.coherence)
                    .collect::<Vec<_>>()
            ),
            descriptor
                .cells
                .iter()
                .map(|cell| if cell.valid { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(";"),
        ));
    }
    fs::write(output_dir.join("topology-anchor-descriptors.csv"), csv)?;
    Ok(())
}

fn write_frame_topology_anchor_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
    let mut csv = String::from(
        "a,b,edge_accepted,topology_anchor_confirmed,anchor_descriptor_matches,anchor_descriptor_weighted_support,mean_anchor_descriptor_position_error,mean_anchor_descriptor_direction_error_deg,mean_anchor_descriptor_distance_deg\n",
    );
    for edge in edges {
        let support = topology_anchor_transform_support(
            &anchors_by_frame[edge.a],
            &anchors_by_frame[edge.b],
            edge.transform_ab,
            6.0,
            45.0_f64.to_radians(),
            35.0_f64.to_radians(),
        );
        csv.push_str(&format!(
            "{},{},{},{},{},{:.4},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.topology_anchor_confirmed),
            support.matches.len(),
            support.weighted_support,
            support.mean_position_error,
            support.mean_direction_error_degrees,
            support.mean_descriptor_distance_degrees,
        ));
    }
    fs::write(output_dir.join("topology-anchor-pairwise.csv"), csv)?;
    Ok(())
}

fn apply_topology_anchor_corroboration(frames: &[FrameInput], edges: &mut [MosaicEdge]) {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
    for edge in edges {
        if !topology_anchor_corroboration_candidate(edge) {
            continue;
        }
        let support = topology_anchor_transform_support(
            &anchors_by_frame[edge.a],
            &anchors_by_frame[edge.b],
            edge.transform_ab,
            6.0,
            45.0_f64.to_radians(),
            35.0_f64.to_radians(),
        );
        if topology_anchor_support_promotes(
            &anchors_by_frame[edge.a],
            &support,
            TOPOLOGY_ANCHOR_PROMOTE_MIN_MATCHES,
            TOPOLOGY_ANCHOR_PROMOTE_MIN_BIFURCATIONS,
        ) {
            edge.accepted = true;
            edge.topology_anchor_confirmed = true;
            edge.promotion_support = support.matches.len();
        }
    }
}

fn apply_combined_topology_promotion(
    frames: &[FrameInput],
    edges: &mut [MosaicEdge],
    measurement: EdgeMeasurementConfig,
) {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
    for edge in edges {
        if edge.accepted || !combined_topology_promotion_descriptor_gate(edge) {
            continue;
        }
        if let Some(candidate) =
            best_combined_topology_promotion_candidate(frames, &anchors_by_frame, edge, measurement)
        {
            apply_topology_promotion_candidate(edge, &candidate);
        }
    }
}

fn best_combined_topology_promotion_candidate(
    frames: &[FrameInput],
    anchors_by_frame: &[Vec<TopologyAnchorDescriptor>],
    edge: &MosaicEdge,
    measurement: EdgeMeasurementConfig,
) -> Option<TopologyPromotionCandidate> {
    let selected_stats =
        topology_hypothesis_stats(frames, anchors_by_frame, edge.a, edge.b, edge.transform_ab);
    if !combined_topology_support_promotes(&selected_stats) {
        return None;
    }
    let mut best = Some(topology_promotion_candidate_from_edge(edge, selected_stats));

    let tentative = match_features(
        &frames[edge.a].features,
        &frames[edge.b].features,
        measurement.matching,
    );
    let ransac = ransac_similarity(
        &frames[edge.a].features,
        &frames[edge.b].features,
        &tentative,
        measurement.ransac_error,
    );
    for hypothesis in &ransac.hypotheses {
        let Some(candidate) = topology_promotion_candidate_from_hypothesis(
            frames,
            anchors_by_frame,
            edge,
            hypothesis,
            measurement,
        ) else {
            continue;
        };
        if !combined_topology_promotion_candidate_gate(&candidate)
            || !combined_topology_support_promotes(&candidate.stats)
        {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|current| topology_promotion_candidate_should_replace(current, &candidate))
        {
            best = Some(candidate);
        }
    }
    best
}

fn topology_promotion_candidate_should_replace(
    current: &TopologyPromotionCandidate,
    candidate: &TopologyPromotionCandidate,
) -> bool {
    let combined_gain = candidate.stats.topology_combined_weighted_support
        - current.stats.topology_combined_weighted_support;
    if combined_gain < 1.0 {
        return false;
    }
    if candidate.orientation_rms_degrees > current.orientation_rms_degrees + 2.0 {
        return false;
    }
    if candidate.pair_distance_rms > current.pair_distance_rms + 0.75 {
        return false;
    }
    if candidate.residual_rms > current.residual_rms + 1.0 {
        return false;
    }
    candidate
        .stats
        .topology_combined_weighted_support
        .total_cmp(&current.stats.topology_combined_weighted_support)
        .then_with(|| candidate.inliers.cmp(&current.inliers))
        .then_with(|| candidate.score.total_cmp(&current.score))
        .is_gt()
}

fn topology_promotion_candidate_from_edge(
    edge: &MosaicEdge,
    stats: TopologyHypothesisStats,
) -> TopologyPromotionCandidate {
    TopologyPromotionCandidate {
        transform: edge.transform_ab,
        stats,
        inliers: edge.inliers,
        average_hamming: edge.average_hamming,
        average_spectral: edge.average_spectral,
        residual_rms: edge.residual_rms,
        inlier_spread: edge.inlier_spread,
        orientation_rms_degrees: edge.orientation_rms_degrees,
        pair_distance_rms: edge.pair_distance_rms,
        overlap_ratio: edge.overlap_ratio,
        neighbor_consistency: edge.neighbor_consistency,
        neighbor_hits: edge.neighbor_hits,
        neighbor_total: edge.neighbor_total,
        geometry_score: edge.geometry_score,
        score: edge.score,
    }
}

fn topology_promotion_candidate_from_hypothesis(
    frames: &[FrameInput],
    anchors_by_frame: &[Vec<TopologyAnchorDescriptor>],
    edge: &MosaicEdge,
    hypothesis: &RansacHypothesis,
    measurement: EdgeMeasurementConfig,
) -> Option<TopologyPromotionCandidate> {
    if hypothesis.inliers.is_empty() {
        return None;
    }
    let first = &frames[edge.a].features;
    let second = &frames[edge.b].features;
    let average_hamming = average_hamming_distance(first, second, &hypothesis.inliers);
    let average_spectral = average_spectral_distance(first, second, &hypothesis.inliers);
    let first_inliers = hypothesis
        .inliers
        .iter()
        .map(|candidate| &first[candidate.a])
        .collect::<Vec<_>>();
    let second_inliers = hypothesis
        .inliers
        .iter()
        .map(|candidate| &second[candidate.b])
        .collect::<Vec<_>>();
    let inlier_spread = feature_spread(&first_inliers).min(feature_spread(&second_inliers));
    let overlap_ratio = patch_overlap_ratio(WIDTH, HEIGHT, hypothesis.transform, 4);
    let neighbor = neighbor_consistency(
        first,
        second,
        &hypothesis.inliers,
        hypothesis.transform,
        28.0,
        7.0,
        35.0_f64.to_radians(),
    );
    let geometry_score = edge_geometry_score(
        hypothesis.inliers.len(),
        average_hamming,
        hypothesis.residual_rms,
        measurement.ransac_error,
        overlap_ratio,
        neighbor.ratio,
    );
    let stats = topology_hypothesis_stats(
        frames,
        anchors_by_frame,
        edge.a,
        edge.b,
        hypothesis.transform,
    );
    let score = hypothesis.inliers.len() as f64 * 100.0 + geometry_score
        - average_hamming
        - hypothesis.residual_rms * 5.0
        - measurement.matching.spectral_weight * average_spectral;
    Some(TopologyPromotionCandidate {
        transform: hypothesis.transform,
        stats,
        inliers: hypothesis.inliers.len(),
        average_hamming,
        average_spectral,
        residual_rms: hypothesis.residual_rms,
        inlier_spread,
        orientation_rms_degrees: hypothesis.orientation_rms_degrees,
        pair_distance_rms: hypothesis.pair_distance_rms,
        overlap_ratio,
        neighbor_consistency: neighbor.ratio,
        neighbor_hits: neighbor.hits,
        neighbor_total: neighbor.total,
        geometry_score,
        score,
    })
}

fn apply_topology_promotion_candidate(
    edge: &mut MosaicEdge,
    candidate: &TopologyPromotionCandidate,
) {
    edge.accepted = true;
    edge.topology_anchor_confirmed = true;
    edge.promotion_support = candidate.stats.anchor_descriptor_matches;
    edge.transform_ab = candidate.transform;
    edge.inliers = candidate.inliers;
    edge.average_hamming = candidate.average_hamming;
    edge.average_spectral = candidate.average_spectral;
    edge.residual_rms = candidate.residual_rms;
    edge.inlier_spread = candidate.inlier_spread;
    edge.orientation_rms_degrees = candidate.orientation_rms_degrees;
    edge.pair_distance_rms = candidate.pair_distance_rms;
    edge.overlap_ratio = candidate.overlap_ratio;
    edge.neighbor_consistency = candidate.neighbor_consistency;
    edge.neighbor_hits = candidate.neighbor_hits;
    edge.neighbor_total = candidate.neighbor_total;
    edge.geometry_score = candidate.geometry_score;
    edge.score = candidate.score;
}

fn combined_topology_promotion_descriptor_gate(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && edge.inliers >= COMBINED_TOPOLOGY_PROMOTE_MIN_INLIERS
        && edge.average_hamming <= COMBINED_TOPOLOGY_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= COMBINED_TOPOLOGY_PROMOTE_MAX_RESIDUAL
        && edge.orientation_rms_degrees <= COMBINED_TOPOLOGY_PROMOTE_MAX_ORIENTATION_RMS_DEGREES
        && edge.pair_distance_rms <= COMBINED_TOPOLOGY_PROMOTE_MAX_PAIR_DISTANCE_RMS
}

fn combined_topology_promotion_candidate_gate(candidate: &TopologyPromotionCandidate) -> bool {
    candidate.inliers >= COMBINED_TOPOLOGY_PROMOTE_MIN_INLIERS
        && candidate.average_hamming <= COMBINED_TOPOLOGY_PROMOTE_MAX_HAMMING
        && candidate.residual_rms <= COMBINED_TOPOLOGY_PROMOTE_MAX_RESIDUAL
        && candidate.orientation_rms_degrees
            <= COMBINED_TOPOLOGY_PROMOTE_MAX_ORIENTATION_RMS_DEGREES
        && candidate.pair_distance_rms <= COMBINED_TOPOLOGY_PROMOTE_MAX_PAIR_DISTANCE_RMS
}

fn combined_topology_support_promotes(stats: &TopologyHypothesisStats) -> bool {
    stats.topology_combined_weighted_support >= COMBINED_TOPOLOGY_PROMOTE_MIN_COMBINED_SUPPORT
        && stats.anchor_descriptor_weighted_support >= COMBINED_TOPOLOGY_PROMOTE_MIN_ANCHOR_SUPPORT
        && stats.topology_weighted_support >= COMBINED_TOPOLOGY_PROMOTE_MIN_HARD_SUPPORT
}

fn topology_anchor_corroboration_candidate(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && !edge.accepted
        && edge.inliers >= TOPOLOGY_ANCHOR_PROMOTE_MIN_INLIERS
        && edge.average_hamming <= TOPOLOGY_ANCHOR_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= TOPOLOGY_ANCHOR_PROMOTE_MAX_RESIDUAL
        && edge.inlier_spread >= TOPOLOGY_ANCHOR_PROMOTE_MIN_SPREAD
        && edge.geometry_score >= TOPOLOGY_ANCHOR_PROMOTE_MIN_GEOMETRY
        && edge.neighbor_consistency >= TOPOLOGY_ANCHOR_PROMOTE_MIN_NEIGHBOR
        && edge.orientation_rms_degrees <= TOPOLOGY_ANCHOR_PROMOTE_MAX_ORIENTATION_RMS_DEGREES
        && edge.pair_distance_rms <= TOPOLOGY_ANCHOR_PROMOTE_MAX_PAIR_DISTANCE_RMS
}

fn topology_anchor_support_promotes(
    first_anchors: &[TopologyAnchorDescriptor],
    support: &AnchorDescriptorSupport,
    min_matches: usize,
    min_bifurcations: usize,
) -> bool {
    if support.matches.len() < min_matches {
        return false;
    }
    let bifurcations = support
        .matches
        .iter()
        .filter(|matched| first_anchors[matched.first].kind == TopologyAnchorKind::Bifurcation)
        .count();
    bifurcations >= min_bifurcations
        && support.weighted_support >= TOPOLOGY_ANCHOR_PROMOTE_MIN_WEIGHTED_SUPPORT
        && support.mean_position_error <= TOPOLOGY_ANCHOR_PROMOTE_MAX_POSITION_ERROR
        && support.mean_direction_error_degrees
            <= TOPOLOGY_ANCHOR_PROMOTE_MAX_DIRECTION_ERROR_DEGREES
        && support.mean_descriptor_distance_degrees
            <= TOPOLOGY_ANCHOR_PROMOTE_MAX_DESCRIPTOR_DISTANCE_DEGREES
}

fn topology_junction_rejection_reason_name(
    reason: TopologyJunctionRejectionReason,
) -> &'static str {
    match reason {
        TopologyJunctionRejectionReason::NoAnchor => "no_anchor",
        TopologyJunctionRejectionReason::LowConfidence => "low_topology_support",
        TopologyJunctionRejectionReason::NearBoundary => "near_boundary",
        TopologyJunctionRejectionReason::InsufficientSustainedBranches => {
            "insufficient_sustained_branches"
        }
        TopologyJunctionRejectionReason::InvalidBranchGeometry => "invalid_branch_geometry",
    }
}

fn format_float_list(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.2}"))
        .collect::<Vec<_>>()
        .join(";")
}

fn format_angle_list(angles: &[f64]) -> String {
    angles
        .iter()
        .map(|angle| format!("{:.1}", angle.to_degrees()))
        .collect::<Vec<_>>()
        .join(";")
}

fn topology_kind_name(kind: RidgeTopologyKind) -> &'static str {
    match kind {
        RidgeTopologyKind::Ending => "ending",
        RidgeTopologyKind::Bifurcation => "bifurcation",
        RidgeTopologyKind::Gap => "gap",
    }
}

fn write_frame_topology_pairwise_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
    let mut csv = String::from(
        "a,b,edge_accepted,topology_anchor_confirmed,topology_support,topology_weighted_support,topology_combined_weighted_support,ending_support,bifurcation_support,gap_support,ordinary_endpoint_support,border_endpoint_matches,uncertain_endpoint_matches,mean_position_error,mean_endpoint_position_error,mean_endpoint_direction_error_deg,anchor_descriptor_matches,anchor_descriptor_weighted_support,mean_anchor_descriptor_position_error,mean_anchor_descriptor_direction_error_deg,mean_anchor_descriptor_distance_deg\n",
    );
    for edge in edges {
        let (ending, bifurcation, gap, mean_error) = topology_transform_support(
            &frames[edge.a].topology,
            &frames[edge.b].topology,
            edge.transform_ab,
            5.0,
        );
        let endpoint_support = endpoint_topology_transform_support(
            &frames[edge.a].topology_endpoints,
            &frames[edge.b].topology_endpoints,
            edge.transform_ab,
            5.0,
            35.0_f64.to_radians(),
        );
        let anchor_support = topology_anchor_transform_support(
            &anchors_by_frame[edge.a],
            &anchors_by_frame[edge.b],
            edge.transform_ab,
            6.0,
            45.0_f64.to_radians(),
            35.0_f64.to_radians(),
        );
        let topology_weighted =
            topology_weighted_support(ending, bifurcation, gap, endpoint_support.ordinary_support);
        let combined_weighted =
            topology_combined_weighted_support(topology_weighted, anchor_support.weighted_support);
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.4},{},{},{},{},{},{},{:.2},{:.2},{:.2},{},{:.4},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.topology_anchor_confirmed),
            ending + bifurcation + gap + endpoint_support.ordinary_support,
            topology_weighted,
            combined_weighted,
            ending,
            bifurcation,
            gap,
            endpoint_support.ordinary_support,
            endpoint_support.border_matches,
            endpoint_support.uncertain_matches,
            mean_error,
            endpoint_support.mean_position_error,
            endpoint_support.mean_direction_error_degrees,
            anchor_support.matches.len(),
            anchor_support.weighted_support,
            anchor_support.mean_position_error,
            anchor_support.mean_direction_error_degrees,
            anchor_support.mean_descriptor_distance_degrees,
        ));
    }
    fs::write(output_dir.join("topology-pairwise.csv"), csv)?;
    Ok(())
}

fn write_frame_topology_comparison_report(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
    let mut scored = edges
        .iter()
        .map(|edge| {
            let stats = topology_hypothesis_stats(
                frames,
                &anchors_by_frame,
                edge.a,
                edge.b,
                edge.transform_ab,
            );
            (edge, stats)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|left, right| {
        right
            .1
            .topology_combined_weighted_support
            .total_cmp(&left.1.topology_combined_weighted_support)
    });

    let mut csv = String::from(
        "category,a,b,accepted,base_accepted,topology_anchor_confirmed,inliers,avg_hamming,residual_rms,orientation_rms_deg,pair_distance_rms,angle_deg,tx,ty,topology_weighted_support,topology_combined_weighted_support,anchor_descriptor_matches,anchor_descriptor_weighted_support\n",
    );
    for (edge, stats) in &scored {
        let category = topology_comparison_category(edge, stats);
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.4},{},{:.4}\n",
            category,
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.topology_anchor_confirmed),
            edge.inliers,
            edge.average_hamming,
            edge.residual_rms,
            edge.orientation_rms_degrees,
            edge.pair_distance_rms,
            edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx,
            edge.transform_ab.ty,
            stats.topology_weighted_support,
            stats.topology_combined_weighted_support,
            stats.anchor_descriptor_matches,
            stats.anchor_descriptor_weighted_support,
        ));
    }
    fs::write(output_dir.join("topology-comparison.csv"), csv)?;

    let mut markdown = String::from(
        "# Topology comparison\n\nThis report ranks descriptor pair transforms by the diagnostic combined topology score.\n\n",
    );
    markdown.push_str("## Top rejected edges by combined topology score\n\n");
    append_topology_comparison_table(
        &mut markdown,
        scored
            .iter()
            .filter(|(edge, stats)| {
                !edge.accepted && stats.topology_combined_weighted_support > 0.0
            })
            .take(15),
    );
    markdown.push_str("\n## Accepted edges with zero combined topology support\n\n");
    append_topology_comparison_table(
        &mut markdown,
        scored
            .iter()
            .filter(|(edge, stats)| {
                edge.accepted && stats.topology_combined_weighted_support <= 0.0
            })
            .take(15),
    );
    markdown.push_str("\n## Topology-promoted accepted edges\n\n");
    append_topology_comparison_table(
        &mut markdown,
        scored
            .iter()
            .filter(|(edge, _)| {
                edge.accepted && edge.topology_anchor_confirmed && !edge.base_accepted
            })
            .take(15),
    );
    fs::write(output_dir.join("topology-comparison.md"), markdown)?;
    Ok(())
}

fn topology_comparison_category(
    edge: &MosaicEdge,
    stats: &TopologyHypothesisStats,
) -> &'static str {
    if edge.accepted && edge.topology_anchor_confirmed && !edge.base_accepted {
        "topology_promoted_accepted"
    } else if edge.accepted && stats.topology_combined_weighted_support <= 0.0 {
        "accepted_without_topology"
    } else if !edge.accepted && stats.topology_combined_weighted_support > 0.0 {
        "rejected_with_topology"
    } else if edge.accepted {
        "accepted_with_topology"
    } else {
        "rejected_without_topology"
    }
}

fn append_topology_comparison_table<'a>(
    markdown: &mut String,
    rows: impl Iterator<Item = &'a (&'a MosaicEdge, TopologyHypothesisStats)>,
) {
    markdown.push_str("| pair | accepted | base | topology promoted | inliers | combined | hard | anchor | angle | tx | ty |\n");
    markdown
        .push_str("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    let mut count = 0;
    for (edge, stats) in rows {
        count += 1;
        markdown.push_str(&format!(
            "| {}↔{} | {} | {} | {} | {} | {:.4} | {} | {:.4} | {:.2} | {:.2} | {:.2} |\n",
            frame_name(edge.a),
            frame_name(edge.b),
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.topology_anchor_confirmed),
            edge.inliers,
            stats.topology_combined_weighted_support,
            stats.topology_weighted_support,
            stats.anchor_descriptor_weighted_support,
            edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx,
            edge.transform_ab.ty,
        ));
    }
    if count == 0 {
        markdown.push_str("| _none_ |  |  |  |  |  |  |  |  |  |  |\n");
    }
}

fn write_frame_hypothesis_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    matching: MatchConfig,
    measurement: EdgeMeasurementConfig,
) -> AppResult<()> {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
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
            let (ending, bifurcation, gap, mean_error) = topology_transform_support(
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
                ending,
                bifurcation,
                gap,
                endpoint_support.ordinary_support,
            );
            let combined_weighted = topology_combined_weighted_support(
                topology_weighted,
                anchor_support.weighted_support,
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
                ending + bifurcation + gap + endpoint_support.ordinary_support,
                topology_weighted,
                combined_weighted,
                ending,
                bifurcation,
                gap,
                endpoint_support.ordinary_support,
                endpoint_support.border_matches,
                endpoint_support.uncertain_matches,
                mean_error,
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

fn write_frame_topology_hypothesis_summary_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
    matching: MatchConfig,
    measurement: EdgeMeasurementConfig,
) -> AppResult<()> {
    let anchor_descriptors = topology_anchor_descriptors(frames);
    let anchors_by_frame = topology_anchors_by_frame(frames.len(), &anchor_descriptors);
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
        let accepted_stats =
            topology_hypothesis_stats(frames, &anchors_by_frame, edge.a, edge.b, edge.transform_ab);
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
                    frames,
                    &anchors_by_frame,
                    edge.a,
                    edge.b,
                    hypothesis.transform,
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

fn topology_transform_support(
    first: &[RidgeTopologyEvent],
    second: &[RidgeTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> (usize, usize, usize, f64) {
    let mut used = vec![false; second.len()];
    let mut ending = 0;
    let mut bifurcation = 0;
    let mut gap = 0;
    let mut error_sum = 0.0;
    let mut matches = 0;
    for event in first {
        let (x, y) = topology_event_anchor(event);
        let (predicted_x, predicted_y) = transform.transform_point(x, y);
        let candidate = second
            .iter()
            .enumerate()
            .filter(|(index, other)| {
                !used[*index]
                    && other.kind == event.kind
                    && topology_gap_lengths_compatible(event, other)
            })
            .map(|(index, other)| {
                let (other_x, other_y) = topology_event_anchor(other);
                (index, (predicted_x - other_x).hypot(predicted_y - other_y))
            })
            .filter(|(_, error)| *error <= max_position_error)
            .min_by(|left, right| left.1.total_cmp(&right.1));
        let Some((index, error)) = candidate else {
            continue;
        };
        used[index] = true;
        error_sum += error;
        matches += 1;
        match event.kind {
            RidgeTopologyKind::Ending => ending += 1,
            RidgeTopologyKind::Bifurcation => bifurcation += 1,
            RidgeTopologyKind::Gap => gap += 1,
        }
    }
    (
        ending,
        bifurcation,
        gap,
        if matches == 0 {
            0.0
        } else {
            error_sum / matches as f64
        },
    )
}

fn topology_event_anchor(event: &RidgeTopologyEvent) -> (f64, f64) {
    match (event.other_x, event.other_y) {
        (Some(other_x), Some(other_y)) => ((event.x + other_x) * 0.5, (event.y + other_y) * 0.5),
        _ => (event.x, event.y),
    }
}

fn topology_gap_lengths_compatible(
    first: &RidgeTopologyEvent,
    second: &RidgeTopologyEvent,
) -> bool {
    match (first.gap_length, second.gap_length) {
        (Some(first), Some(second)) => (first - second).abs() <= 3.0,
        (None, None) => true,
        _ => false,
    }
}

fn topology_weighted_support(
    ending: usize,
    bifurcation: usize,
    gap: usize,
    ordinary_endpoint: usize,
) -> usize {
    ending + ordinary_endpoint + bifurcation * 3 + gap * 2
}

fn topology_combined_weighted_support(
    topology_weighted_support: usize,
    anchor_descriptor_weighted_support: f64,
) -> f64 {
    topology_weighted_support as f64
        + anchor_descriptor_weighted_support * TOPOLOGY_ANCHOR_COMBINED_SUPPORT_WEIGHT
}

fn topology_hypothesis_stats(
    frames: &[FrameInput],
    anchors_by_frame: &[Vec<TopologyAnchorDescriptor>],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
) -> TopologyHypothesisStats {
    let (ending, bifurcation, gap, mean_topology_error) = topology_transform_support(
        &frames[first].topology,
        &frames[second].topology,
        transform,
        5.0,
    );
    let endpoint_support = endpoint_topology_transform_support(
        &frames[first].topology_endpoints,
        &frames[second].topology_endpoints,
        transform,
        5.0,
        35.0_f64.to_radians(),
    );
    let anchor_support = topology_anchor_transform_support(
        &anchors_by_frame[first],
        &anchors_by_frame[second],
        transform,
        6.0,
        45.0_f64.to_radians(),
        35.0_f64.to_radians(),
    );
    let topology_support = ending + bifurcation + gap + endpoint_support.ordinary_support;
    let topology_weighted_support =
        topology_weighted_support(ending, bifurcation, gap, endpoint_support.ordinary_support);
    let topology_combined_weighted_support = topology_combined_weighted_support(
        topology_weighted_support,
        anchor_support.weighted_support,
    );
    TopologyHypothesisStats {
        topology_support,
        topology_weighted_support,
        topology_combined_weighted_support,
        ending_support: ending,
        bifurcation_support: bifurcation,
        gap_support: gap,
        ordinary_endpoint_support: endpoint_support.ordinary_support,
        border_endpoint_matches: endpoint_support.border_matches,
        uncertain_endpoint_matches: endpoint_support.uncertain_matches,
        mean_topology_error,
        mean_endpoint_position_error: endpoint_support.mean_position_error,
        mean_endpoint_direction_error_degrees: endpoint_support.mean_direction_error_degrees,
        anchor_descriptor_matches: anchor_support.matches.len(),
        anchor_descriptor_weighted_support: anchor_support.weighted_support,
        mean_anchor_descriptor_position_error: anchor_support.mean_position_error,
        mean_anchor_descriptor_direction_error_degrees: anchor_support.mean_direction_error_degrees,
        mean_anchor_descriptor_distance_degrees: anchor_support.mean_descriptor_distance_degrees,
    }
}

fn topology_anchor_descriptors(frames: &[FrameInput]) -> Vec<TopologyAnchorDescriptor> {
    let mut descriptors = Vec::new();
    for (frame_index, frame) in frames.iter().enumerate() {
        let mut anchor_index = 0;
        for event in &frame.topology {
            match event.kind {
                RidgeTopologyKind::Ending | RidgeTopologyKind::Bifurcation => {
                    let kind = match event.kind {
                        RidgeTopologyKind::Ending => TopologyAnchorKind::Ending,
                        RidgeTopologyKind::Bifurcation => TopologyAnchorKind::Bifurcation,
                        RidgeTopologyKind::Gap => unreachable!(),
                    };
                    let reference_direction = event.directions.first().copied().unwrap_or(0.0);
                    descriptors.push(build_topology_anchor_descriptor(
                        frame,
                        frame_index,
                        anchor_index,
                        kind,
                        event.x,
                        event.y,
                        reference_direction,
                        event.confidence,
                        event.directions.clone(),
                    ));
                    anchor_index += 1;
                }
                RidgeTopologyKind::Gap => {}
            }
        }
    }
    descriptors
}

fn topology_anchors_by_frame(
    frame_count: usize,
    descriptors: &[TopologyAnchorDescriptor],
) -> Vec<Vec<TopologyAnchorDescriptor>> {
    let mut by_frame = vec![Vec::new(); frame_count];
    for descriptor in descriptors {
        by_frame[descriptor.frame].push(descriptor.clone());
    }
    by_frame
}

fn build_topology_anchor_descriptor(
    frame: &FrameInput,
    frame_index: usize,
    anchor_index: usize,
    kind: TopologyAnchorKind,
    x: f64,
    y: f64,
    reference_direction: f64,
    confidence: f64,
    branch_directions: Vec<f64>,
) -> TopologyAnchorDescriptor {
    let offsets = topology_anchor_descriptor_offsets();
    let mut cells = Vec::with_capacity(offsets.len() * offsets.len());
    let cos = reference_direction.cos();
    let sin = reference_direction.sin();
    for dy in &offsets {
        for dx in &offsets {
            let sample_x = x + dx * cos - dy * sin;
            let sample_y = y + dx * sin + dy * cos;
            let rounded_x = sample_x.round() as isize;
            let rounded_y = sample_y.round() as isize;
            let valid = rounded_x >= 0
                && rounded_y >= 0
                && rounded_x < WIDTH as isize
                && rounded_y < HEIGHT as isize;
            if !valid {
                cells.push(RidgeFlowCell {
                    dx: *dx,
                    dy: *dy,
                    relative_orientation: 0.0,
                    coherence: 0.0,
                    valid: false,
                });
                continue;
            }
            let index = rounded_y as usize * WIDTH + rounded_x as usize;
            let coherence = frame.topology_coherence[index];
            let orientation = frame.topology_orientation[index];
            let relative_orientation = (orientation - reference_direction).rem_euclid(PI);
            let hard_ridge = frame.topology_binary.pixels()[index] > 0;
            cells.push(RidgeFlowCell {
                dx: *dx,
                dy: *dy,
                relative_orientation,
                coherence,
                valid: hard_ridge && coherence >= 0.05,
            });
        }
    }
    TopologyAnchorDescriptor {
        frame: frame_index,
        anchor_index,
        kind,
        x,
        y,
        reference_direction,
        confidence,
        branch_directions,
        cells,
    }
}

fn topology_anchor_descriptor_offsets() -> Vec<f64> {
    let steps =
        (TOPOLOGY_ANCHOR_DESCRIPTOR_RADIUS / TOPOLOGY_ANCHOR_DESCRIPTOR_SPACING).ceil() as isize;
    (-steps..=steps)
        .map(|step| step as f64 * TOPOLOGY_ANCHOR_DESCRIPTOR_SPACING)
        .collect()
}

fn topology_anchor_kind_name(kind: TopologyAnchorKind) -> &'static str {
    match kind {
        TopologyAnchorKind::Ending => "ending",
        TopologyAnchorKind::Bifurcation => "bifurcation",
    }
}

fn topology_anchor_transform_support(
    first: &[TopologyAnchorDescriptor],
    second: &[TopologyAnchorDescriptor],
    transform: SimilarityTransform,
    max_position_error: f64,
    max_direction_error: f64,
    max_descriptor_distance: f64,
) -> AnchorDescriptorSupport {
    let mut candidates = Vec::new();
    for (first_index, descriptor) in first.iter().enumerate() {
        let (predicted_x, predicted_y) = transform.transform_point(descriptor.x, descriptor.y);
        for (second_index, other) in second.iter().enumerate() {
            if descriptor.kind != other.kind {
                continue;
            }
            let position_error = (predicted_x - other.x).hypot(predicted_y - other.y);
            if position_error > max_position_error {
                continue;
            }
            let direction_error =
                topology_anchor_direction_error(descriptor, other, transform.angle);
            if direction_error > max_direction_error {
                continue;
            }
            let Some((descriptor_distance, shared_cells)) =
                topology_anchor_descriptor_distance(descriptor, other)
            else {
                continue;
            };
            if descriptor_distance > max_descriptor_distance {
                continue;
            }
            let confidence = (descriptor.confidence.max(0.0) * other.confidence.max(0.0)).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let direction_score = (1.0 - direction_error / max_direction_error).max(0.0);
            let descriptor_score = (1.0 - descriptor_distance / max_descriptor_distance).max(0.0);
            let coverage_score = (shared_cells as f64 / 12.0).min(1.0);
            candidates.push(AnchorDescriptorMatch {
                first: first_index,
                second: second_index,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                descriptor_distance_degrees: descriptor_distance.to_degrees(),
                shared_cells,
                score: confidence
                    * position_score
                    * (0.25 + 0.75 * direction_score)
                    * (0.25 + 0.75 * descriptor_score)
                    * coverage_score,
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
    AnchorDescriptorSupport {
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
        mean_descriptor_distance_degrees: retained
            .iter()
            .map(|candidate| candidate.descriptor_distance_degrees)
            .sum::<f64>()
            / retained.len().max(1) as f64,
        weighted_support: retained.iter().map(|candidate| candidate.score).sum(),
        matches: retained,
    }
}

fn topology_anchor_direction_error(
    first: &TopologyAnchorDescriptor,
    second: &TopologyAnchorDescriptor,
    transform_angle: f64,
) -> f64 {
    if first.kind == TopologyAnchorKind::Bifurcation
        && first.branch_directions.len() == second.branch_directions.len()
        && !first.branch_directions.is_empty()
    {
        soft_direction_set_error(
            &first.branch_directions,
            &second.branch_directions,
            transform_angle,
        )
    } else {
        circular_direction_error(
            first.reference_direction + transform_angle,
            second.reference_direction,
        )
    }
}

fn topology_anchor_descriptor_distance(
    first: &TopologyAnchorDescriptor,
    second: &TopologyAnchorDescriptor,
) -> Option<(f64, usize)> {
    let mut weighted_error = 0.0;
    let mut weight_sum = 0.0;
    let mut shared_cells = 0;
    for (left, right) in first.cells.iter().zip(&second.cells) {
        if !left.valid || !right.valid {
            continue;
        }
        let weight = (left.coherence * right.coherence).sqrt();
        if weight <= 0.0 {
            continue;
        }
        let error = axial_angle_delta(left.relative_orientation, right.relative_orientation);
        weighted_error += error * weight;
        weight_sum += weight;
        shared_cells += 1;
    }
    (shared_cells >= 6 && weight_sum > 0.0).then_some((weighted_error / weight_sum, shared_cells))
}

#[derive(Clone, Debug, Default)]
struct EndpointTopologySupport {
    ordinary_support: usize,
    border_matches: usize,
    uncertain_matches: usize,
    mean_position_error: f64,
    mean_direction_error_degrees: f64,
    matches: Vec<EndpointTopologyMatch>,
}

#[derive(Clone, Debug)]
struct EndpointTopologyMatch {
    first: usize,
    second: usize,
    class: RidgeEndpointClass,
    hard_support: bool,
    position_error: f64,
    direction_error_degrees: f64,
    score: f64,
}

fn endpoint_topology_transform_support(
    first: &[RidgeTopologyEndpoint],
    second: &[RidgeTopologyEndpoint],
    transform: SimilarityTransform,
    max_position_error: f64,
    max_direction_error: f64,
) -> EndpointTopologySupport {
    let mut candidates = Vec::new();
    for (first_index, endpoint) in first.iter().enumerate() {
        let (predicted_x, predicted_y) = transform.transform_point(endpoint.x, endpoint.y);
        let predicted_direction = endpoint.outward_direction + transform.angle;
        for (second_index, other) in second.iter().enumerate() {
            if endpoint.class != other.class {
                continue;
            }
            let position_error = (predicted_x - other.x).hypot(predicted_y - other.y);
            if position_error > max_position_error {
                continue;
            }
            let direction_error =
                circular_direction_error(predicted_direction, other.outward_direction);
            if direction_error > max_direction_error {
                continue;
            }
            let confidence = (endpoint.confidence.max(0.0) * other.confidence.max(0.0)).sqrt();
            let position_score = (1.0 - position_error / max_position_error).max(0.0);
            let direction_score = (1.0 - direction_error / max_direction_error).max(0.0);
            let hard_support = endpoint.class == RidgeEndpointClass::Ordinary;
            let class_weight = if hard_support { 1.0 } else { 0.35 };
            candidates.push(EndpointTopologyMatch {
                first: first_index,
                second: second_index,
                class: endpoint.class,
                hard_support,
                position_error,
                direction_error_degrees: direction_error.to_degrees(),
                score: class_weight * confidence * position_score * (0.25 + 0.75 * direction_score),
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
    let ordinary_support = retained
        .iter()
        .filter(|candidate| candidate.class == RidgeEndpointClass::Ordinary)
        .count();
    let border_matches = retained
        .iter()
        .filter(|candidate| candidate.class == RidgeEndpointClass::BorderTruncated)
        .count();
    let uncertain_matches = retained
        .iter()
        .filter(|candidate| candidate.class == RidgeEndpointClass::UncertaintyTruncated)
        .count();
    EndpointTopologySupport {
        ordinary_support,
        border_matches,
        uncertain_matches,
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
    }
}

#[derive(Clone, Debug, Default)]
struct SoftTopologySupport {
    anchor_support: usize,
    geometry_support: usize,
    continuation_support: usize,
    junction_support: usize,
    weighted_support: f64,
    mean_position_error: f64,
    mean_direction_error_degrees: f64,
    matches: Vec<SoftTopologyMatch>,
}

#[derive(Clone, Debug)]
struct SoftTopologyMatch {
    first: usize,
    second: usize,
    position_error: f64,
    direction_error_degrees: f64,
    length_error: f64,
    score: f64,
    geometry_consistent: bool,
}

fn soft_topology_transform_support(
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

fn circular_direction_error(first: f64, second: f64) -> f64 {
    let delta = (first - second).rem_euclid(2.0 * PI);
    delta.min(2.0 * PI - delta)
}

fn average_hamming_distance(
    first: &[Feature],
    second: &[Feature],
    inliers: &[finger_bio_core::FeatureMatch],
) -> f64 {
    if inliers.is_empty() {
        return 9_999.0;
    }
    inliers
        .iter()
        .map(|candidate| {
            first[candidate.a]
                .descriptor
                .hamming_distance(&second[candidate.b].descriptor) as f64
        })
        .sum::<f64>()
        / inliers.len() as f64
}

fn average_spectral_distance(
    first: &[Feature],
    second: &[Feature],
    inliers: &[finger_bio_core::FeatureMatch],
) -> f64 {
    if inliers.is_empty() {
        return 9_999.0;
    }
    inliers
        .iter()
        .map(|candidate| {
            spectral_distance(&first[candidate.a].spectral, &second[candidate.b].spectral)
        })
        .sum::<f64>()
        / inliers.len() as f64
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
        "a,b,evidence_kind,descriptor_geometry_accepted,descriptor_corroboration_candidate,component_id,accepted,base_accepted,relaxed_accepted,topology_anchor_confirmed,provisional,cycle_confirmed,expanded,promotion_support,inliers,distinct_hypotheses,second_best_inliers,inlier_margin,hypothesis_score_margin,orientation_rms_deg,pair_distance_rms,avg_hamming,avg_spectral,residual_rms,inlier_spread,estimated_overlap_ratio,overlap_ncc,overlap_corr,overlap_pixels,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty\n",
    );
    for edge in ordered {
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        csv.push_str(&format!(
            "{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.4},{:.2},{:.2},{:.3},{:.4},{:.4},{},{:.3},{},{},{:.2},{:.2},{:.2},{:.2},{:.2}\n",
            frame_name(edge.a),
            frame_name(edge.b),
            edge.evidence_kind,
            yes_no(edge.descriptor_geometry_accepted),
            yes_no(edge.descriptor_corroboration_candidate),
            component,
            yes_no(edge.accepted),
            yes_no(edge.base_accepted),
            yes_no(edge.relaxed_accepted),
            yes_no(edge.topology_anchor_confirmed),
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
    topology_polarity: TopologyPolarity,
) -> AppResult<()> {
    let components = connected_components(frames.len(), edges);
    let placed = poses.iter().filter(|pose| pose.is_some()).count();
    let mean_foreground = frames
        .iter()
        .map(|frame| frame.foreground_coverage)
        .sum::<f64>()
        / frames.len().max(1) as f64;
    let mut report = format!(
        "FT9201 frame stitch report\n=========================\n\nevidence_mode: {}\ntopology_polarity: {}\npatch_size: {}x{}\nmosaic_render_scale: {}x\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\ncorroboration_candidates: {}\naccepted_edges: {}\ntopology_anchor_confirmed_edges: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\nmean_foreground_coverage: {:.4}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- hypothesis-pairwise.csv\n- hypothesis-inliers.csv\n- topology-events.csv\n- topology-endpoints.csv\n- topology-soft.csv\n- topology-junctions.csv\n- topology-rejections.csv\n- topology-trace-junctions.csv\n- topology-pairwise.csv\n- patches/*.{{raw,pgm}}\n- preprocessed/*-foreground.pgm\n- preprocessed/*-normalized.pgm\n- preprocessed/*-gabor.pgm\n- descriptors/index.md\n- descriptors/flow.md\n- descriptors/<patch>/*.png\n- descriptors/flow/*.png\n- mosaic.pgm\n- mosaic-layers.tiff\n- mosaic-normalized.pgm\n- mosaic-gabor.pgm\n\nMosaic images are rendered on an upscaled diagnostic canvas with bilinear sampling for frame intensities and nearest-neighbour sampling for foreground masks. This improves visual quality only; descriptor matching and edge acceptance use the original frame geometry. `mosaic-layers.tiff` stores each placed raw-frame mosaic layer as a transparent RGBA TIFF page for inspection in image editors such as GIMP.\n\nTopology confirmation can promote a descriptor-only edge only when descriptor geometry is already sane and hard topology / hard-topology anchored ridge-flow descriptors agree. The stricter default path requires at least two anchored ridge-flow descriptor matches including one bifurcation; `--enable-combined-topology-promotion` enables an experimental combined hard-topology plus anchor-flow score gate. Source pixels are not used for pair acceptance.\n\nNo ground-truth patch positions are known for real captured frames, so this report omits placement error metrics.\n",
        if edges
            .first()
            .is_some_and(|edge| edge.evidence_kind == EdgeEvidenceKind::ImageAssisted)
        {
            "image-assisted-legacy"
        } else {
            "descriptor-only"
        },
        topology_polarity_name(topology_polarity),
        WIDTH,
        HEIGHT,
        FRAME_STITCH_MOSAIC_RENDER_SCALE,
        frames.len(),
        placed,
        edges.len(),
        edges.iter().filter(|edge| edge.base_accepted).count(),
        edges
            .iter()
            .filter(|edge| edge.descriptor_corroboration_candidate)
            .count(),
        edges.iter().filter(|edge| edge.accepted).count(),
        edges
            .iter()
            .filter(|edge| edge.topology_anchor_confirmed)
            .count(),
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
    report = report.replace(
        "- hypothesis-inliers.csv\n",
        "- hypothesis-inliers.csv\n- topology-hypothesis-summary.csv\n- hypothesis-soft-matches.csv\n- hypothesis-endpoint-matches.csv\n- hypothesis-anchor-descriptor-matches.csv\n",
    );
    report = report.replace(
        "- topology-trace-junctions.csv\n",
        "- topology-trace-junctions.csv\n- topology-anchor-descriptors.csv\n- topology-anchor-pairwise.csv\n- topology-comparison.csv\n- topology-comparison.md\n",
    );
    report.push_str(&program_arguments_report());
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
    lines.push(program_arguments_report());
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
) -> AppResult<FrameGallery> {
    let mut tiles = vec![
        gallery_tile_from_gray("Raw frame", &frame.raw),
        gallery_tile_from_gray("Gabor", &frame.topology_gabor),
        gallery_tile_from_gray("Foreground confidence", &frame.foreground),
        gallery_tile_with_annotations(
            "Descriptor keypoints",
            &frame.raw,
            feature_annotations(&frame.features),
            vec![LegendEntry::new([255, 196, 64], "keypoint")],
        ),
        gallery_tile_with_annotations(
            "Hard topology events",
            &frame.raw,
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new([34, 211, 238], "ending + direction"),
                LegendEntry::new([244, 63, 94], "bifurcation arms"),
                LegendEntry::new([74, 222, 128], "gap"),
            ],
        ),
        gallery_tile_from_gray("Topology binary", &frame.topology_binary),
        gallery_tile_from_gray("Topology uncertainty", &frame.topology_uncertainty),
        gallery_tile_from_rgb(
            "Topology evidence",
            frame.topology_binary.width(),
            frame.topology_binary.height(),
            topology_evidence_rgb(&frame.topology_binary, &frame.topology_uncertainty),
        ),
        gallery_tile_from_rgb_with_annotations(
            "Topology orientation field",
            frame.topology_gabor.width(),
            frame.topology_gabor.height(),
            gray_to_rgb(frame.topology_gabor.pixels()),
            topology_orientation_field_annotations(
                frame.topology_gabor.width(),
                frame.topology_gabor.height(),
                &frame.topology_orientation,
                &frame.topology_coherence,
            ),
            vec![LegendEntry::new([34, 211, 238], "local ridge/valley axis")],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Topology anchor descriptors",
            frame.topology_gabor.width(),
            frame.topology_gabor.height(),
            gray_to_rgb(frame.topology_gabor.pixels()),
            topology_anchor_descriptor_annotations(frame),
            vec![
                LegendEntry::new([244, 63, 94], "bifurcation anchor + arms"),
                LegendEntry::new([34, 211, 238], "ending anchor + direction"),
                LegendEntry::new([74, 222, 128], "hard-ridge descriptor sample axis"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Skeleton overlay",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, [255, 255, 0]),
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new([255, 255, 0], "skeleton"),
                LegendEntry::new([34, 211, 238], "ending + direction"),
                LegendEntry::new([244, 63, 94], "bifurcation arms"),
                LegendEntry::new([74, 222, 128], "gap"),
            ],
        ),
        gallery_tile_with_annotations(
            "Topology endpoints",
            &frame.raw,
            endpoint_annotations(&frame.topology_endpoints),
            vec![
                LegendEntry::new([34, 211, 238], "ordinary endpoint"),
                LegendEntry::new([96, 165, 250], "border endpoint"),
                LegendEntry::new([232, 121, 249], "uncertain endpoint"),
            ],
        ),
        gallery_tile_with_annotations(
            "Soft topology",
            &frame.raw,
            soft_topology_annotations(&frame.topology_soft),
            vec![
                LegendEntry::new([74, 222, 128], "continuation"),
                LegendEntry::new([232, 121, 249], "junction arms"),
                LegendEntry::new([250, 204, 21], "branch anomaly"),
            ],
        ),
        gallery_tile_with_annotations(
            "Junction candidates",
            &frame.raw,
            topology_candidate_annotations(
                &frame.topology_junction_candidates,
                &frame.topology_junction_rejections,
                &frame.topology,
            ),
            vec![
                LegendEntry::new([251, 146, 60], "candidate"),
                LegendEntry::new([249, 115, 22], "rejected sustained arms"),
                LegendEntry::new([244, 63, 94], "accepted bifurcation"),
                LegendEntry::new([34, 211, 238], "accepted ending"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Trace mask overlay",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_trace_mask, [255, 128, 0]),
            topology_candidate_annotations(
                &frame.topology_trace_junction_candidates,
                &[],
                &frame.topology,
            ),
            vec![
                LegendEntry::new([255, 128, 0], "trace mask"),
                LegendEntry::new([251, 146, 60], "trace candidate arms"),
                LegendEntry::new([244, 63, 94], "accepted bifurcation"),
                LegendEntry::new([34, 211, 238], "accepted ending"),
            ],
        ),
        gallery_tile_with_annotations(
            "Trace junction candidates",
            &frame.raw,
            topology_candidate_annotations(
                &frame.topology_trace_junction_candidates,
                &[],
                &frame.topology,
            ),
            vec![
                LegendEntry::new([251, 146, 60], "trace candidate"),
                LegendEntry::new([244, 63, 94], "accepted bifurcation"),
                LegendEntry::new([34, 211, 238], "accepted ending"),
            ],
        ),
    ];
    if frame.features.is_empty() {
        return write_frame_gallery_assets(output, name, &tiles);
    }
    let features = &frame.features[..frame.features.len().min(32)];
    let columns = features.len().clamp(1, 8);
    let rows = features.len().div_ceil(columns);
    let gap = 2;
    let bit_side = 16;
    let bit_width = columns * bit_side + (columns - 1) * gap;
    let bit_height = rows * bit_side + (rows - 1) * gap;
    let mut bit_sheet_color = vec![128; bit_width * bit_height * 3];
    let spectral_width = 20;
    let spectral_height = 20;
    let sheet_width = columns * spectral_width + (columns - 1) * gap;
    let sheet_height = rows * spectral_height + (rows - 1) * gap;
    let mut spectral_sheet_color = vec![128; sheet_width * sheet_height * 3];
    for (index, feature) in features.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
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
    tiles.push(gallery_tile_from_rgb(
        "Descriptor bits",
        bit_width,
        bit_height,
        bit_sheet_color,
    ));
    tiles.push(gallery_tile_from_rgb(
        "Spectral descriptors",
        sheet_width,
        sheet_height,
        spectral_sheet_color,
    ));
    write_frame_gallery_assets(output, name, &tiles)
}

struct FrameGallery {
    name: String,
    flow_relative_path: String,
    assets: Vec<GalleryAsset>,
}

struct GalleryAsset {
    caption: &'static str,
    relative_path: String,
    legend: Vec<LegendEntry>,
}

struct GalleryTile {
    caption: &'static str,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    annotations: Vec<GalleryAnnotation>,
    legend: Vec<LegendEntry>,
}

#[derive(Clone)]
enum GalleryAnnotation {
    Cross {
        x: f64,
        y: f64,
        color: [u8; 3],
        radius: f64,
        width: usize,
    },
    Line {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        color: [u8; 3],
        width: usize,
    },
    Arrow {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        color: [u8; 3],
        width: usize,
    },
}

#[derive(Clone)]
struct LegendEntry {
    color: [u8; 3],
    label: &'static str,
}

impl LegendEntry {
    fn new(color: [u8; 3], label: &'static str) -> Self {
        Self { color, label }
    }
}

fn gallery_tile_from_gray(caption: &'static str, image: &GrayImage) -> GalleryTile {
    gallery_tile_from_rgb(
        caption,
        image.width(),
        image.height(),
        gray_to_rgb(image.pixels()),
    )
}

fn gallery_tile_from_rgb(
    caption: &'static str,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
) -> GalleryTile {
    GalleryTile {
        caption,
        width,
        height,
        pixels,
        annotations: Vec::new(),
        legend: Vec::new(),
    }
}

fn gallery_tile_from_rgb_with_annotations(
    caption: &'static str,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    annotations: Vec<GalleryAnnotation>,
    legend: Vec<LegendEntry>,
) -> GalleryTile {
    GalleryTile {
        caption,
        width,
        height,
        pixels,
        annotations,
        legend,
    }
}

fn gallery_tile_with_annotations(
    caption: &'static str,
    image: &GrayImage,
    annotations: Vec<GalleryAnnotation>,
    legend: Vec<LegendEntry>,
) -> GalleryTile {
    GalleryTile {
        caption,
        width: image.width(),
        height: image.height(),
        pixels: gray_to_rgb(image.pixels()),
        annotations,
        legend,
    }
}

fn write_frame_gallery_assets(
    output: &Path,
    name: &str,
    tiles: &[GalleryTile],
) -> AppResult<FrameGallery> {
    const SCALE: usize = 4;

    let frame_dir = output.join(name);
    fs::create_dir_all(&frame_dir)?;
    let mut assets = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let file_name = format!("{}.png", gallery_tile_slug(tile.caption));
        let (width, height, pixels) = render_gallery_tile(tile, SCALE);
        save_rgb_png(&frame_dir.join(&file_name), width, height, &pixels)?;
        assets.push(GalleryAsset {
            caption: tile.caption,
            relative_path: format!("{name}/{file_name}"),
            legend: tile.legend.clone(),
        });
    }
    let flow_relative_path = write_frame_flow_png(output, name, tiles)?;
    Ok(FrameGallery {
        name: name.to_owned(),
        flow_relative_path,
        assets,
    })
}

fn render_gallery_tile(tile: &GalleryTile, scale: usize) -> (usize, usize, Vec<u8>) {
    let width = tile.width * scale;
    let height = tile.height * scale;
    let mut pixels = vec![0; width * height * 3];
    paste_upscaled_rgb_tile(
        &mut pixels,
        width,
        height,
        tile.width,
        tile.height,
        &tile.pixels,
        0,
        0,
        scale,
    );
    draw_gallery_annotations(&mut pixels, width, height, &tile.annotations, 0, 0, scale);
    (width, height, pixels)
}

fn gallery_tile_slug(caption: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in caption.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
    }
    if slug.ends_with('-') {
        slug.pop();
    }
    slug
}

struct FlowNodeSpec {
    id: &'static str,
    caption: &'static str,
    x: usize,
    y: usize,
}

struct FlowEdgeSpec {
    from: &'static str,
    to: &'static str,
}

fn write_frame_flow_png(output: &Path, name: &str, tiles: &[GalleryTile]) -> AppResult<String> {
    const WIDTH: usize = 1_400;
    const HEIGHT: usize = 1_340;
    const NODE_WIDTH: usize = 180;
    const NODE_HEIGHT: usize = 220;
    const IMAGE_MAX_WIDTH: usize = 150;
    const IMAGE_MAX_HEIGHT: usize = 150;

    let flow_dir = output.join("flow");
    fs::create_dir_all(&flow_dir)?;
    let mut pixels = vec![15; WIDTH * HEIGHT * 3];
    for chunk in pixels.chunks_mut(3) {
        chunk.copy_from_slice(&[15, 23, 42]);
    }
    draw_text_rgb(
        &mut pixels,
        WIDTH,
        HEIGHT,
        32,
        24,
        &format!("{name} descriptor artifact flow"),
        3,
        [248, 250, 252],
    );
    draw_text_rgb(
        &mut pixels,
        WIDTH,
        HEIGHT,
        32,
        58,
        "arrows show primary diagnostic image lineage",
        2,
        [203, 213, 225],
    );

    let nodes = flow_node_specs();
    let edges = flow_edge_specs();
    draw_flow_edges_rectilinear(
        &mut pixels,
        WIDTH,
        HEIGHT,
        &nodes,
        &edges,
        tiles,
        NODE_WIDTH,
        NODE_HEIGHT,
    );

    for node in nodes {
        if let Some(tile) = tile_by_caption(tiles, node.caption) {
            draw_flow_node(
                &mut pixels,
                WIDTH,
                HEIGHT,
                &node,
                tile,
                NODE_WIDTH,
                NODE_HEIGHT,
                IMAGE_MAX_WIDTH,
                IMAGE_MAX_HEIGHT,
            );
        }
    }

    let file_name = format!("{name}-flow.png");
    save_rgb_png(&flow_dir.join(&file_name), WIDTH, HEIGHT, &pixels)?;
    Ok(format!("flow/{file_name}"))
}

fn flow_node_specs() -> Vec<FlowNodeSpec> {
    vec![
        FlowNodeSpec {
            id: "raw",
            caption: "Raw frame",
            x: 32,
            y: 520,
        },
        FlowNodeSpec {
            id: "gabor",
            caption: "Gabor",
            x: 260,
            y: 280,
        },
        FlowNodeSpec {
            id: "foreground",
            caption: "Foreground confidence",
            x: 260,
            y: 760,
        },
        FlowNodeSpec {
            id: "topology_binary",
            caption: "Topology binary",
            x: 488,
            y: 80,
        },
        FlowNodeSpec {
            id: "keypoints",
            caption: "Descriptor keypoints",
            x: 488,
            y: 640,
        },
        FlowNodeSpec {
            id: "topology_uncertainty",
            caption: "Topology uncertainty",
            x: 488,
            y: 360,
        },
        FlowNodeSpec {
            id: "descriptor_bits",
            caption: "Descriptor bits",
            x: 716,
            y: 540,
        },
        FlowNodeSpec {
            id: "topology_evidence",
            caption: "Topology evidence",
            x: 716,
            y: 220,
        },
        FlowNodeSpec {
            id: "topology_orientation",
            caption: "Topology orientation field",
            x: 716,
            y: 20,
        },
        FlowNodeSpec {
            id: "topology_anchor_descriptors",
            caption: "Topology anchor descriptors",
            x: 944,
            y: 20,
        },
        FlowNodeSpec {
            id: "spectral",
            caption: "Spectral descriptors",
            x: 716,
            y: 780,
        },
        FlowNodeSpec {
            id: "trace_mask",
            caption: "Trace mask overlay",
            x: 716,
            y: 1_020,
        },
        FlowNodeSpec {
            id: "skeleton",
            caption: "Skeleton overlay",
            x: 944,
            y: 220,
        },
        FlowNodeSpec {
            id: "trace_junctions",
            caption: "Trace junction candidates",
            x: 944,
            y: 1_020,
        },
        FlowNodeSpec {
            id: "hard_events",
            caption: "Hard topology events",
            x: 1_172,
            y: 100,
        },
        FlowNodeSpec {
            id: "endpoints",
            caption: "Topology endpoints",
            x: 1_172,
            y: 340,
        },
        FlowNodeSpec {
            id: "junctions",
            caption: "Junction candidates",
            x: 1_172,
            y: 580,
        },
        FlowNodeSpec {
            id: "soft_topology",
            caption: "Soft topology",
            x: 1_172,
            y: 820,
        },
    ]
}

fn flow_edge_specs() -> Vec<FlowEdgeSpec> {
    vec![
        FlowEdgeSpec {
            from: "raw",
            to: "gabor",
        },
        FlowEdgeSpec {
            from: "raw",
            to: "foreground",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "keypoints",
        },
        FlowEdgeSpec {
            from: "foreground",
            to: "keypoints",
        },
        FlowEdgeSpec {
            from: "keypoints",
            to: "descriptor_bits",
        },
        FlowEdgeSpec {
            from: "keypoints",
            to: "spectral",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "topology_binary",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "topology_uncertainty",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "topology_orientation",
        },
        FlowEdgeSpec {
            from: "topology_binary",
            to: "topology_evidence",
        },
        FlowEdgeSpec {
            from: "topology_uncertainty",
            to: "topology_evidence",
        },
        FlowEdgeSpec {
            from: "topology_binary",
            to: "skeleton",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "hard_events",
        },
        FlowEdgeSpec {
            from: "topology_orientation",
            to: "hard_events",
        },
        FlowEdgeSpec {
            from: "hard_events",
            to: "topology_anchor_descriptors",
        },
        FlowEdgeSpec {
            from: "topology_orientation",
            to: "topology_anchor_descriptors",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "endpoints",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "junctions",
        },
        FlowEdgeSpec {
            from: "topology_uncertainty",
            to: "soft_topology",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "soft_topology",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "trace_mask",
        },
        FlowEdgeSpec {
            from: "trace_mask",
            to: "trace_junctions",
        },
    ]
}

fn find_flow_node<'a>(nodes: &'a [FlowNodeSpec], id: &str) -> Option<&'a FlowNodeSpec> {
    nodes.iter().find(|node| node.id == id)
}

fn tile_by_caption<'a>(tiles: &'a [GalleryTile], caption: &str) -> Option<&'a GalleryTile> {
    tiles.iter().find(|tile| tile.caption == caption)
}

#[allow(clippy::too_many_arguments)]
fn draw_flow_edges_rectilinear(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    nodes: &[FlowNodeSpec],
    edges: &[FlowEdgeSpec],
    tiles: &[GalleryTile],
    node_width: usize,
    node_height: usize,
) {
    const EDGE_COLOR: [u8; 3] = [148, 163, 184];
    const LINE_WIDTH: usize = 3;

    for source in nodes {
        if tile_by_caption(tiles, source.caption).is_none() {
            continue;
        }
        let mut targets = edges
            .iter()
            .filter(|edge| edge.from == source.id)
            .filter_map(|edge| find_flow_node(nodes, edge.to))
            .filter(|target| tile_by_caption(tiles, target.caption).is_some())
            .collect::<Vec<_>>();
        if targets.is_empty() {
            continue;
        }
        targets.sort_by_key(|target| (target.x, target.y));
        let source_x = (source.x + node_width) as f64;
        let source_y = (source.y + node_height / 2) as f64;
        let bus_x = flow_bus_x(source, &targets, node_width);
        let min_y = targets
            .iter()
            .map(|target| flow_target_y(target, node_height))
            .fold(source_y, f64::min);
        let max_y = targets
            .iter()
            .map(|target| flow_target_y(target, node_height))
            .fold(source_y, f64::max);

        draw_rgb_line_fine(
            pixels, width, height, source_x, source_y, bus_x, source_y, LINE_WIDTH, EDGE_COLOR,
        );
        draw_rgb_line_fine(
            pixels, width, height, bus_x, min_y, bus_x, max_y, LINE_WIDTH, EDGE_COLOR,
        );
        for target in targets {
            let target_x = target.x as f64;
            let target_y = flow_target_y(target, node_height);
            draw_rgb_line_fine(
                pixels, width, height, bus_x, target_y, target_x, target_y, LINE_WIDTH, EDGE_COLOR,
            );
            draw_arrow_head_rgb(
                pixels,
                width,
                height,
                target_x - 1.0,
                target_y,
                0.0,
                LINE_WIDTH,
                EDGE_COLOR,
            );
        }
    }
}

fn flow_bus_x(source: &FlowNodeSpec, targets: &[&FlowNodeSpec], node_width: usize) -> f64 {
    let source_right = (source.x + node_width) as f64;
    let nearest_target_left = targets
        .iter()
        .map(|target| target.x)
        .min()
        .unwrap_or(source.x + node_width) as f64;
    let available = nearest_target_left - source_right;
    if available > 56.0 {
        source_right + available * 0.45
    } else {
        let offset: f64 = match source.id {
            "topology_binary" => 12.0,
            "topology_uncertainty" => 24.0,
            "keypoints" => 36.0,
            "foreground" => 36.0,
            "trace_mask" => 24.0,
            _ => 20.0,
        };
        source_right + offset.min((available - 4.0).max(12.0))
    }
}

fn flow_target_y(target: &FlowNodeSpec, node_height: usize) -> f64 {
    (target.y + node_height / 2) as f64
}

#[allow(clippy::too_many_arguments)]
fn draw_arrow_head_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    angle: f64,
    line_width: usize,
    color: [u8; 3],
) {
    let head = 6.0 + line_width as f64;
    for offset in [150.0_f64.to_radians(), -150.0_f64.to_radians()] {
        draw_rgb_line_fine(
            pixels,
            width,
            height,
            x,
            y,
            x + (angle + offset).cos() * head,
            y + (angle + offset).sin() * head,
            line_width,
            color,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_flow_node(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    node: &FlowNodeSpec,
    tile: &GalleryTile,
    node_width: usize,
    node_height: usize,
    image_max_width: usize,
    image_max_height: usize,
) {
    fill_rect_rgb(
        pixels,
        width,
        height,
        node.x,
        node.y,
        node_width,
        node_height,
        [226, 232, 240],
    );
    fill_rect_rgb(
        pixels,
        width,
        height,
        node.x + 2,
        node.y + 2,
        node_width - 4,
        node_height - 4,
        [30, 41, 59],
    );
    let (rendered_width, rendered_height, rendered_pixels) = render_gallery_tile(tile, 4);
    let (thumb_width, thumb_height, thumb_pixels) = fit_rgb_nearest(
        rendered_width,
        rendered_height,
        &rendered_pixels,
        image_max_width,
        image_max_height,
    );
    let image_x = node.x + (node_width - thumb_width) / 2;
    let image_y = node.y + 12;
    paste_rgb_tile(
        pixels,
        width,
        thumb_width,
        thumb_height,
        &thumb_pixels,
        image_x,
        image_y,
    );
    draw_wrapped_centered_text_rgb(
        pixels,
        width,
        height,
        node.x + 8,
        node.y + image_max_height + 24,
        node_width - 16,
        node.caption,
        2,
        [248, 250, 252],
    );
}

fn fit_rgb_nearest(
    source_width: usize,
    source_height: usize,
    source: &[u8],
    max_width: usize,
    max_height: usize,
) -> (usize, usize, Vec<u8>) {
    let width_scale = max_width as f64 / source_width.max(1) as f64;
    let height_scale = max_height as f64 / source_height.max(1) as f64;
    let scale = width_scale.min(height_scale).min(1.0);
    let output_width = ((source_width as f64 * scale).round() as usize).max(1);
    let output_height = ((source_height as f64 * scale).round() as usize).max(1);
    let mut output = vec![0; output_width * output_height * 3];
    for y in 0..output_height {
        let source_y = ((y as f64 / scale).floor() as usize).min(source_height - 1);
        for x in 0..output_width {
            let source_x = ((x as f64 / scale).floor() as usize).min(source_width - 1);
            let source_index = (source_y * source_width + source_x) * 3;
            let output_index = (y * output_width + x) * 3;
            output[output_index..output_index + 3]
                .copy_from_slice(&source[source_index..source_index + 3]);
        }
    }
    (output_width, output_height, output)
}

fn write_descriptor_index_markdown(output: &Path, galleries: &[FrameGallery]) -> AppResult<()> {
    let mut markdown = String::from(
        "# Descriptor galleries\n\n\
         These diagnostics are generated from the descriptor/topology pipeline. \
         Images are rendered at 4x frame resolution so annotations can be drawn \
         above the source-pixel grid.\n\n\
         See [`flow.md`](flow.md) for artifact-lineage flowcharts using the same images.\n\n",
    );

    for gallery in galleries {
        markdown.push_str(&format!("## {}\n\n", gallery.name));
        for chunk in gallery.assets.chunks(3) {
            markdown.push_str("| | | |\n| --- | --- | --- |\n");
            markdown.push('|');
            for asset in chunk {
                markdown.push(' ');
                markdown.push_str(&gallery_table_cell(&gallery.name, asset));
                markdown.push_str(" |");
            }
            for _ in chunk.len()..3 {
                markdown.push_str("  |");
            }
            markdown.push_str("\n\n");
        }
    }

    fs::write(output.join("index.md"), markdown)?;
    Ok(())
}

fn write_descriptor_flow_markdown(output: &Path, galleries: &[FrameGallery]) -> AppResult<()> {
    let mut markdown = String::from(
        "# Descriptor artifact flow\n\n\
         Each section shows how the per-frame diagnostic images relate to one \
         another. The flowcharts are rendered as PNG files by `finger-bio` so \
         they work in Markdown viewers that cannot render Mermaid image nodes. \
         Arrows describe artifact lineage only; real frame stitching still uses \
         descriptors and derived topology rather than source-image comparison. \
         Several overlay tiles are drawn on top of the raw frame; those raw \
         backing-image relationships are implicit so the rendered flow can stay \
         planar and non-crossing.\n\n\
         See [`index.md`](index.md) for the individual image tiles as a plain gallery.\n\n",
    );

    for gallery in galleries {
        markdown.push_str(&format!("## {}\n\n", gallery.name));
        markdown.push_str(&format!(
            "![{} artifact flow]({})\n\n",
            markdown_escape_attr(&gallery.name),
            markdown_escape_attr(&gallery.flow_relative_path),
        ));
    }

    fs::write(output.join("flow.md"), markdown)?;
    Ok(())
}

fn gallery_table_cell(frame_name: &str, asset: &GalleryAsset) -> String {
    let mut cell = format!(
        "<img src=\"{}\" alt=\"{}: {}\" /><br><strong>{}</strong>",
        markdown_escape_attr(&asset.relative_path),
        markdown_escape_attr(frame_name),
        markdown_escape_attr(asset.caption),
        markdown_escape_html(asset.caption),
    );
    for entry in &asset.legend {
        cell.push_str(&format!(
            "<br><span style=\"color: rgb({}, {}, {});\">■</span> {}",
            entry.color[0],
            entry.color[1],
            entry.color[2],
            markdown_escape_html(entry.label),
        ));
    }
    cell
}

fn markdown_escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn markdown_escape_attr(value: &str) -> String {
    markdown_escape_html(value).replace('"', "&quot;")
}

#[allow(clippy::too_many_arguments)]
fn paste_upscaled_rgb_tile(
    output: &mut [u8],
    output_width: usize,
    output_height: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
    scale: usize,
) {
    for y in 0..tile_height {
        for x in 0..tile_width {
            let tile_index = (y * tile_width + x) * 3;
            let color = [tile[tile_index], tile[tile_index + 1], tile[tile_index + 2]];
            fill_rect_rgb(
                output,
                output_width,
                output_height,
                offset_x + x * scale,
                offset_y + y * scale,
                scale,
                scale,
                color,
            );
        }
    }
}

fn draw_gallery_annotations(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    annotations: &[GalleryAnnotation],
    offset_x: usize,
    offset_y: usize,
    scale: usize,
) {
    let map_x = |x: f64| offset_x as f64 + (x + 0.5) * scale as f64;
    let map_y = |y: f64| offset_y as f64 + (y + 0.5) * scale as f64;
    for annotation in annotations {
        match *annotation {
            GalleryAnnotation::Cross {
                x,
                y,
                color,
                radius,
                width: line_width,
            } => draw_cross_rgb_fine(
                pixels,
                width,
                height,
                map_x(x),
                map_y(y),
                radius * scale as f64,
                line_width,
                color,
            ),
            GalleryAnnotation::Line {
                x0,
                y0,
                x1,
                y1,
                color,
                width: line_width,
            } => draw_rgb_line_fine(
                pixels,
                width,
                height,
                map_x(x0),
                map_y(y0),
                map_x(x1),
                map_y(y1),
                line_width,
                color,
            ),
            GalleryAnnotation::Arrow {
                x0,
                y0,
                x1,
                y1,
                color,
                width: line_width,
            } => draw_rgb_arrow_fine(
                pixels,
                width,
                height,
                map_x(x0),
                map_y(y0),
                map_x(x1),
                map_y(y1),
                line_width,
                color,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    rect_width: usize,
    rect_height: usize,
    color: [u8; 3],
) {
    let end_y = (y + rect_height).min(height);
    let end_x = (x + rect_width).min(width);
    for yy in y..end_y {
        for xx in x..end_x {
            let index = (yy * width + xx) * 3;
            pixels[index..index + 3].copy_from_slice(&color);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_wrapped_centered_text_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    max_width: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let max_chars = (max_width / (6 * scale)).max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        let proposed_len = if current.is_empty() {
            word.len()
        } else {
            current.len() + 1 + word.len()
        };
        if proposed_len > max_chars && !current.is_empty() {
            lines.push(current);
            current = word.to_owned();
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    for (index, line) in lines.iter().take(3).enumerate() {
        let line_width = text_width(line, scale);
        let line_x = x + max_width.saturating_sub(line_width) / 2;
        draw_text_rgb(
            pixels,
            width,
            height,
            line_x,
            y + index * 8 * scale,
            line,
            scale,
            color,
        );
    }
}

fn draw_text_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let mut cursor = x;
    for character in text.chars() {
        draw_char_rgb(pixels, width, height, cursor, y, character, scale, color);
        cursor += 6 * scale;
    }
}

fn draw_char_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    character: char,
    scale: usize,
    color: [u8; 3],
) {
    for (glyph_y, row) in glyph_5x7(character).iter().enumerate() {
        for glyph_x in 0..5 {
            if row & (1 << (4 - glyph_x)) != 0 {
                fill_rect_rgb(
                    pixels,
                    width,
                    height,
                    x + glyph_x * scale,
                    y + glyph_y * scale,
                    scale,
                    scale,
                    color,
                );
            }
        }
    }
}

fn text_width(text: &str, scale: usize) -> usize {
    text.chars().count().saturating_mul(6).saturating_sub(1) * scale
}

fn glyph_5x7(character: char) -> [u8; 7] {
    match character.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b00110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        ' ' => [0; 7],
        _ => [0b11111, 0b00001, 0b00010, 0b00100, 0b00100, 0, 0b00100],
    }
}

fn feature_annotations(features: &[Feature]) -> Vec<GalleryAnnotation> {
    features
        .iter()
        .map(|feature| GalleryAnnotation::Cross {
            x: feature.x as f64,
            y: feature.y as f64,
            color: [255, 196, 64],
            radius: 1.25,
            width: 2,
        })
        .collect()
}

fn endpoint_annotations(endpoints: &[RidgeTopologyEndpoint]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for endpoint in endpoints {
        let color = match endpoint.class {
            RidgeEndpointClass::Ordinary => [34, 211, 238],
            RidgeEndpointClass::BorderTruncated => [96, 165, 250],
            RidgeEndpointClass::UncertaintyTruncated => [232, 121, 249],
        };
        annotations.push(GalleryAnnotation::Cross {
            x: endpoint.x,
            y: endpoint.y,
            color,
            radius: 1.5,
            width: 2,
        });
        annotations.push(GalleryAnnotation::Arrow {
            x0: endpoint.x,
            y0: endpoint.y,
            x1: endpoint.x + endpoint.outward_direction.cos() * 10.0,
            y1: endpoint.y + endpoint.outward_direction.sin() * 10.0,
            color,
            width: 3,
        });
    }
    annotations
}

fn topology_annotations(events: &[RidgeTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            RidgeTopologyKind::Ending => [34, 211, 238],
            RidgeTopologyKind::Bifurcation => [244, 63, 94],
            RidgeTopologyKind::Gap => [74, 222, 128],
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: 2,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn soft_topology_annotations(events: &[SoftTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            SoftTopologyKind::Continuation => [74, 222, 128],
            SoftTopologyKind::Junction => [232, 121, 249],
            SoftTopologyKind::BranchAnomaly => [250, 204, 21],
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: 2,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * soft_topology_direction_length(event.kind),
                y1: event.y + direction.sin() * soft_topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn topology_candidate_annotations(
    candidates: &[RidgeTopologyEvent],
    rejections: &[TopologyJunctionRejection],
    accepted: &[RidgeTopologyEvent],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in candidates {
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color: [251, 146, 60],
            radius: 3.0,
            width: 2,
        });
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * 10.0,
                y1: event.y + direction.sin() * 10.0,
                color: [251, 146, 60],
                width: 2,
            });
        }
    }
    for rejection in rejections {
        annotations.push(GalleryAnnotation::Cross {
            x: rejection.x,
            y: rejection.y,
            color: [249, 115, 22],
            radius: 2.5,
            width: 2,
        });
        for direction in &rejection.sustained_branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: rejection.x,
                y0: rejection.y,
                x1: rejection.x + direction.cos() * 10.0,
                y1: rejection.y + direction.sin() * 10.0,
                color: [249, 115, 22],
                width: 2,
            });
        }
    }
    for event in accepted {
        let color = match event.kind {
            RidgeTopologyKind::Ending => [34, 211, 238],
            RidgeTopologyKind::Bifurcation => [244, 63, 94],
            RidgeTopologyKind::Gap => [74, 222, 128],
        };
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn topology_direction_length(kind: RidgeTopologyKind) -> f64 {
    match kind {
        RidgeTopologyKind::Ending => 10.0,
        RidgeTopologyKind::Bifurcation => 12.0,
        RidgeTopologyKind::Gap => 8.0,
    }
}

fn soft_topology_direction_length(kind: SoftTopologyKind) -> f64 {
    match kind {
        SoftTopologyKind::Continuation => 10.0,
        SoftTopologyKind::Junction | SoftTopologyKind::BranchAnomaly => 12.0,
    }
}

fn topology_orientation_field_annotations(
    width: usize,
    height: usize,
    orientations: &[f64],
    coherence: &[f64],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    let step = 8;
    let half_length = 4.0;
    for y in (step / 2..height).step_by(step) {
        for x in (step / 2..width).step_by(step) {
            let index = y * width + x;
            if index >= orientations.len() || index >= coherence.len() || coherence[index] < 0.10 {
                continue;
            }
            let angle = orientations[index];
            annotations.push(GalleryAnnotation::Line {
                x0: x as f64 - angle.cos() * half_length,
                y0: y as f64 - angle.sin() * half_length,
                x1: x as f64 + angle.cos() * half_length,
                y1: y as f64 + angle.sin() * half_length,
                color: [34, 211, 238],
                width: 2,
            });
        }
    }
    annotations
}

fn topology_anchor_descriptor_annotations(frame: &FrameInput) -> Vec<GalleryAnnotation> {
    let descriptors = topology_anchor_descriptors(std::slice::from_ref(frame));
    let mut annotations = Vec::new();
    for descriptor in &descriptors {
        let anchor_color = match descriptor.kind {
            TopologyAnchorKind::Ending => [34, 211, 238],
            TopologyAnchorKind::Bifurcation => [244, 63, 94],
        };
        annotations.push(GalleryAnnotation::Cross {
            x: descriptor.x,
            y: descriptor.y,
            color: anchor_color,
            radius: 2.5,
            width: 3,
        });
        for direction in &descriptor.branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: descriptor.x,
                y0: descriptor.y,
                x1: descriptor.x + direction.cos() * 12.0,
                y1: descriptor.y + direction.sin() * 12.0,
                color: anchor_color,
                width: 3,
            });
        }
        for cell in &descriptor.cells {
            if !cell.valid {
                continue;
            }
            let (sample_x, sample_y) = topology_anchor_sample_position(descriptor, cell);
            annotations.push(GalleryAnnotation::Cross {
                x: sample_x,
                y: sample_y,
                color: [74, 222, 128],
                radius: 0.8,
                width: 1,
            });
            let angle = descriptor.reference_direction + cell.relative_orientation;
            annotations.push(GalleryAnnotation::Line {
                x0: sample_x - angle.cos() * 3.0,
                y0: sample_y - angle.sin() * 3.0,
                x1: sample_x + angle.cos() * 3.0,
                y1: sample_y + angle.sin() * 3.0,
                color: [74, 222, 128],
                width: 2,
            });
        }
    }
    annotations
}

fn topology_anchor_sample_position(
    descriptor: &TopologyAnchorDescriptor,
    cell: &RidgeFlowCell,
) -> (f64, f64) {
    let cos = descriptor.reference_direction.cos();
    let sin = descriptor.reference_direction.sin();
    (
        descriptor.x + cell.dx * cos - cell.dy * sin,
        descriptor.y + cell.dx * sin + cell.dy * cos,
    )
}

fn draw_mask_overlay_color(image: &GrayImage, mask: &GrayImage, color: [u8; 3]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(image.pixels().len() * 3);
    for (value, keep) in image.pixels().iter().zip(mask.pixels()) {
        if *keep > 0 {
            pixels.extend(color);
        } else {
            pixels.extend([*value; 3]);
        }
    }
    pixels
}

#[allow(clippy::too_many_arguments)]
fn draw_cross_rgb_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    radius: f64,
    line_width: usize,
    color: [u8; 3],
) {
    draw_rgb_line_fine(
        pixels,
        width,
        height,
        x - radius,
        y,
        x + radius,
        y,
        line_width,
        color,
    );
    draw_rgb_line_fine(
        pixels,
        width,
        height,
        x,
        y - radius,
        x,
        y + radius,
        line_width,
        color,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_rgb_arrow_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    line_width: usize,
    color: [u8; 3],
) {
    draw_rgb_line_fine(pixels, width, height, x0, y0, x1, y1, line_width, color);
    let angle = (y1 - y0).atan2(x1 - x0);
    let head = 5.0 + line_width as f64;
    for offset in [150.0_f64.to_radians(), -150.0_f64.to_radians()] {
        draw_rgb_line_fine(
            pixels,
            width,
            height,
            x1,
            y1,
            x1 + (angle + offset).cos() * head,
            y1 + (angle + offset).sin() * head,
            line_width,
            color,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rgb_line_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    line_width: usize,
    color: [u8; 3],
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    let radius = (line_width as isize - 1) / 2;
    for step in 0..=steps.max(1) {
        let fraction = step as f64 / steps.max(1) as f64;
        let x = (x0 + (x1 - x0) * fraction).round() as isize;
        let y = (y0 + (y1 - y0) * fraction).round() as isize;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                set_rgb(pixels, width, height, x + dx, y + dy, color);
            }
        }
    }
}

fn set_rgb(pixels: &mut [u8], width: usize, height: usize, x: isize, y: isize, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
        let index = (y as usize * width + x as usize) * 3;
        pixels[index..index + 3].copy_from_slice(&color);
    }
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

fn gray_to_rgb(pixels: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(pixels.len() * 3);
    for value in pixels {
        rgb.extend([*value, *value, *value]);
    }
    rgb
}

fn topology_evidence_rgb(hard_ridge: &GrayImage, uncertainty: &GrayImage) -> Vec<u8> {
    hard_ridge
        .pixels()
        .iter()
        .zip(uncertainty.pixels())
        .flat_map(|(ridge, uncertain)| {
            let value = if *ridge != 0 {
                0
            } else if *uncertain != 0 {
                127
            } else {
                255
            };
            [value, value, value]
        })
        .collect()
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
    rotate_scaled_nearest(image, angle_degrees, 1)
}

fn rotate_scaled_nearest(image: &GrayImage, angle_degrees: f64, scale: usize) -> Vec<Option<u8>> {
    let scale = scale.max(1);
    if angle_degrees == 0.0 {
        return scale_image_nearest(image, scale);
    }
    let angle = angle_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let cx = (image.width() - 1) as f64 / 2.0;
    let cy = (image.height() - 1) as f64 / 2.0;
    let out_width = image.width() * scale;
    let out_height = image.height() * scale;
    let mut output = vec![None; out_width * out_height];
    for y in 0..out_height {
        let yy = scaled_output_coordinate(y, scale) - cy;
        for x in 0..out_width {
            let xx = scaled_output_coordinate(x, scale) - cx;
            let sx = cosine * xx + sine * yy + cx;
            let sy = -sine * xx + cosine * yy + cy;
            let ix = sx.round_ties_even() as isize;
            let iy = sy.round_ties_even() as isize;
            if ix >= 0 && iy >= 0 && ix < image.width() as isize && iy < image.height() as isize {
                output[y * out_width + x] =
                    Some(image.pixels()[iy as usize * image.width() + ix as usize]);
            }
        }
    }
    output
}

fn rotate_scaled_bilinear(image: &GrayImage, angle_degrees: f64, scale: usize) -> Vec<Option<u8>> {
    let scale = scale.max(1);
    if angle_degrees == 0.0 && scale == 1 {
        return image.pixels().iter().copied().map(Some).collect();
    }
    let angle = angle_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let cx = (image.width() - 1) as f64 / 2.0;
    let cy = (image.height() - 1) as f64 / 2.0;
    let out_width = image.width() * scale;
    let out_height = image.height() * scale;
    let mut output = vec![None; out_width * out_height];
    for y in 0..out_height {
        let yy = scaled_output_coordinate(y, scale) - cy;
        for x in 0..out_width {
            let xx = scaled_output_coordinate(x, scale) - cx;
            let sx = cosine * xx + sine * yy + cx;
            let sy = -sine * xx + cosine * yy + cy;
            output[y * out_width + x] = bilinear_sample(image, sx, sy);
        }
    }
    output
}

fn scale_image_nearest(image: &GrayImage, scale: usize) -> Vec<Option<u8>> {
    let out_width = image.width() * scale;
    let out_height = image.height() * scale;
    let mut output = vec![None; out_width * out_height];
    for y in 0..out_height {
        let source_y = y / scale;
        for x in 0..out_width {
            let source_x = x / scale;
            output[y * out_width + x] = Some(image.pixels()[source_y * image.width() + source_x]);
        }
    }
    output
}

fn scaled_output_coordinate(value: usize, scale: usize) -> f64 {
    (value as f64 + 0.5) / scale as f64 - 0.5
}

fn bilinear_sample(image: &GrayImage, x: f64, y: f64) -> Option<u8> {
    if !(0.0..=(image.width() - 1) as f64).contains(&x)
        || !(0.0..=(image.height() - 1) as f64).contains(&y)
    {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let wx = x - x0 as f64;
    let wy = y - y0 as f64;
    let top_left = f64::from(image.pixels()[y0 * image.width() + x0]);
    let top_right = f64::from(image.pixels()[y0 * image.width() + x1]);
    let bottom_left = f64::from(image.pixels()[y1 * image.width() + x0]);
    let bottom_right = f64::from(image.pixels()[y1 * image.width() + x1]);
    let top = top_left.mul_add(1.0 - wx, top_right * wx);
    let bottom = bottom_left.mul_add(1.0 - wx, bottom_right * wx);
    Some(top.mul_add(1.0 - wy, bottom * wy).round().clamp(0.0, 255.0) as u8)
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
    let (mosaic, width, height, _) = compose_used_mosaic(
        frames,
        foregrounds,
        &used,
        MosaicRenderOptions {
            scale: FRAME_STITCH_MOSAIC_RENDER_SCALE,
            smooth_pixels: true,
        },
    )?;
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
    compose_used_mosaic(
        frames,
        foregrounds,
        &used,
        MosaicRenderOptions {
            scale: 1,
            smooth_pixels: false,
        },
    )
}

fn write_layered_mosaic_tiff(
    path: &Path,
    frames: &[GrayImage],
    placements: &[Option<(isize, isize, f64)>],
) -> AppResult<()> {
    let used: Vec<_> = placements
        .iter()
        .enumerate()
        .filter_map(|(index, placement)| placement.map(|(x, y, angle)| (index, x, y, angle)))
        .collect();
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut tiff = tiff::encoder::TiffEncoder::new(writer)?;
    if used.is_empty() {
        tiff.write_image::<tiff::encoder::colortype::RGBA8>(1, 1, &[255, 255, 255, 0])?;
        return Ok(());
    }
    let scale = FRAME_STITCH_MOSAIC_RENDER_SCALE;
    let canvas = mosaic_render_canvas(frames, &used, scale);
    for (frame_index, x0, y0, angle) in used {
        let frame = &frames[frame_index];
        let frame_width = frame.width() * scale;
        let frame_height = frame.height() * scale;
        let rotated = rotate_scaled_bilinear(frame, angle, scale);
        let mut layer = vec![0_u8; canvas.width * canvas.height * 4];
        for pixel in layer.chunks_exact_mut(4) {
            pixel[0] = 255;
            pixel[1] = 255;
            pixel[2] = 255;
            pixel[3] = 0;
        }
        let scaled_x0 = x0 * scale as isize;
        let scaled_y0 = y0 * scale as isize;
        for y in 0..frame_height {
            for x in 0..frame_width {
                let Some(value) = rotated[y * frame_width + x] else {
                    continue;
                };
                let output_x = (scaled_x0 - canvas.min_x) as usize + x;
                let output_y = (scaled_y0 - canvas.min_y) as usize + y;
                let output = (output_y * canvas.width + output_x) * 4;
                layer[output] = value;
                layer[output + 1] = value;
                layer[output + 2] = value;
                layer[output + 3] = 255;
            }
        }
        let label = layered_mosaic_label(frame_index, x0, y0, angle);
        let mut image = tiff.new_image::<tiff::encoder::colortype::RGBA8>(
            canvas.width as u32,
            canvas.height as u32,
        )?;
        image
            .encoder()
            .write_tag(tiff::tags::Tag::ImageDescription, label.as_str())?;
        image
            .encoder()
            .write_tag(tiff::tags::Tag::Unknown(285), label.as_str())?;
        image.write_data(&layer)?;
    }
    Ok(())
}

fn layered_mosaic_label(frame_index: usize, x: isize, y: isize, angle_degrees: f64) -> String {
    format!(
        "{} x={:+} y={:+} angle={:+.2}",
        frame_name(frame_index),
        x,
        y,
        angle_degrees
    )
}

#[derive(Clone, Copy)]
struct MosaicRenderOptions {
    scale: usize,
    smooth_pixels: bool,
}

#[derive(Clone, Copy)]
struct MosaicRenderCanvas {
    min_x: isize,
    min_y: isize,
    width: usize,
    height: usize,
}

fn mosaic_render_canvas(
    frames: &[GrayImage],
    used: &[(usize, isize, isize, f64)],
    scale: usize,
) -> MosaicRenderCanvas {
    let mut corners = Vec::new();
    for (index, x0, y0, _) in used {
        let frame = &frames[*index];
        let frame_width = frame.width() * scale;
        let frame_height = frame.height() * scale;
        let scaled_x = *x0 * scale as isize;
        let scaled_y = *y0 * scale as isize;
        corners.push((scaled_x, scaled_y));
        corners.push((
            scaled_x + frame_width as isize,
            scaled_y + frame_height as isize,
        ));
    }
    let min_x = corners.iter().map(|(x, _)| *x).min().unwrap_or(0);
    let min_y = corners.iter().map(|(_, y)| *y).min().unwrap_or(0);
    let max_x = corners.iter().map(|(x, _)| *x).max().unwrap_or(1);
    let max_y = corners.iter().map(|(_, y)| *y).max().unwrap_or(1);
    MosaicRenderCanvas {
        min_x,
        min_y,
        width: (max_x - min_x).max(1) as usize,
        height: (max_y - min_y).max(1) as usize,
    }
}

fn compose_used_mosaic(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    used: &[(usize, isize, isize, f64)],
    options: MosaicRenderOptions,
) -> AppResult<(GrayImage, usize, usize, usize)> {
    let scale = options.scale.max(1);
    let mut rotated = Vec::new();
    for (index, _, _, angle) in used {
        let frame = &frames[*index];
        let frame_width = frame.width() * scale;
        let frame_height = frame.height() * scale;
        let image = if options.smooth_pixels {
            rotate_scaled_bilinear(frame, *angle, scale)
        } else {
            rotate_scaled_nearest(frame, *angle, scale)
        };
        let foreground = foregrounds
            .map(|foregrounds| rotate_scaled_nearest(&foregrounds[*index], *angle, scale));
        rotated.push((*index, image, foreground, frame_width, frame_height));
    }
    if used.is_empty() {
        let image = GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: 1,
                height: 1,
            },
            vec![255],
        )?;
        return Ok((image, 1, 1, 0));
    }
    let canvas = mosaic_render_canvas(frames, used, scale);
    let out_width = canvas.width;
    let out_height = canvas.height;
    let mut pixels = vec![255_u8; out_width * out_height];
    let mut support = vec![-1_i16; out_width * out_height];
    for ((_, x0, y0, _), (_, image, foreground, frame_width, frame_height)) in
        used.iter().zip(rotated.iter())
    {
        let scaled_x0 = *x0 * scale as isize;
        let scaled_y0 = *y0 * scale as isize;
        for y in 0..*frame_height {
            for x in 0..*frame_width {
                let Some(value) = image[y * frame_width + x] else {
                    continue;
                };
                let ox = (scaled_x0 - canvas.min_x) as usize + x;
                let oy = (scaled_y0 - canvas.min_y) as usize + y;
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

fn program_arguments_report() -> String {
    let arguments: Vec<_> = std::env::args_os()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect();
    let command = arguments
        .iter()
        .map(|argument| shell_quote(argument))
        .collect::<Vec<_>>()
        .join(" ");
    let mut report = format!("\ncommand: {command}\nprogram_arguments:\n");
    for argument in arguments.iter().skip(1) {
        report.push_str(&format!("- {}\n", shell_quote(argument)));
    }
    report
}

fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "_@%+=:,./-".contains(character))
    {
        value.to_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\"'\"'"))
    }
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
    fn shell_quotes_arguments_for_reproducible_frame_reports() {
        assert_eq!(shell_quote("--output-dir"), "--output-dir");
        assert_eq!(shell_quote("two words"), "'two words'");
        assert_eq!(shell_quote("it's"), "'it'\"'\"'s'");
        assert_eq!(shell_quote(""), "''");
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
    fn topology_support_counts_events_under_transform() {
        let event = |kind, x, y| RidgeTopologyEvent {
            kind,
            x,
            y,
            other_x: None,
            other_y: None,
            confidence: 1.0,
            boundary_distance: 8.0,
            directions: Vec::new(),
            gap_length: None,
        };
        let first = vec![
            event(RidgeTopologyKind::Ending, 10.0, 12.0),
            event(RidgeTopologyKind::Bifurcation, 20.0, 18.0),
        ];
        let second = vec![
            event(RidgeTopologyKind::Ending, 14.0, 9.0),
            event(RidgeTopologyKind::Bifurcation, 24.0, 15.0),
        ];
        let support = topology_transform_support(
            &first,
            &second,
            SimilarityTransform {
                angle: 0.0,
                tx: 4.0,
                ty: -3.0,
            },
            1.0,
        );
        assert_eq!((support.0, support.1, support.2), (1, 1, 0));
        assert!(support.3 < 1.0e-9);
    }

    #[test]
    fn soft_topology_support_separates_anchor_and_direction_agreement() {
        let transform = SimilarityTransform {
            angle: 10.0_f64.to_radians(),
            tx: 4.0,
            ty: -3.0,
        };
        let first = vec![SoftTopologyEvent {
            kind: SoftTopologyKind::Junction,
            x: 10.0,
            y: 12.0,
            other_x: None,
            other_y: None,
            confidence: 1.0,
            directions: vec![0.0, 120.0_f64.to_radians(), 240.0_f64.to_radians()],
            length: 7.0,
            uncertainty_fraction: 1.0,
        }];
        let (x, y) = transform.transform_point(10.0, 12.0);
        let aligned = vec![SoftTopologyEvent {
            kind: SoftTopologyKind::Junction,
            x,
            y,
            other_x: None,
            other_y: None,
            confidence: 1.0,
            directions: first[0]
                .directions
                .iter()
                .map(|direction| direction + transform.angle)
                .collect(),
            length: 7.0,
            uncertainty_fraction: 1.0,
        }];
        let support = soft_topology_transform_support(&first, &aligned, transform, 6.0);
        assert_eq!(support.anchor_support, 1);
        assert_eq!(support.geometry_support, 1);
        assert!(support.mean_position_error < 1.0e-9);
        assert!(support.mean_direction_error_degrees < 1.0e-9);

        let mut direction_mismatch = aligned;
        direction_mismatch[0].directions = vec![0.0, 10.0_f64.to_radians(), 20.0_f64.to_radians()];
        let support = soft_topology_transform_support(&first, &direction_mismatch, transform, 6.0);
        assert_eq!(support.anchor_support, 1);
        assert_eq!(support.geometry_support, 0);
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
