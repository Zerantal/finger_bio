#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::struct_excessive_bools,
    clippy::too_many_lines
)]

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::f64::consts::PI;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, ValueEnum};
use finger_bio_core::{
    DescriptorEvidence, DescriptorMode, EdgeAcceptanceConfig, EdgeEvidenceKind,
    EdgeMeasurementConfig, Feature, FeatureConfig, ForegroundConfig, GrayImage, ImageDimensions,
    MatchConfig, MosaicEdge, PatchEvidence, RansacHypothesis, RidgeEndpointClass,
    RidgeTopologyEndpoint, RidgeTopologyEvent, RidgeTopologyKind, SimilarityTransform,
    apply_edge_acceptance, axial_angle_delta, connected_components, edge_geometry_score,
    extract_features, feature_spread, match_features, measure_descriptor_edge, measure_mosaic_edge,
    neighbor_consistency, patch_overlap_ratio, ransac_similarity, ridge_foreground_confidence,
    spectral_distance, transform_angle_error_degrees, transform_translation_error,
};
use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

type AppError = Box<dyn Error + Send + Sync>;
type AppResult<T> = Result<T, AppError>;

const TOPOLOGY_ANCHOR_DESCRIPTOR_SPACING: f64 = 8.0;
const TOPOLOGY_ANCHOR_DESCRIPTOR_RADIUS: f64 = 96.0;
const TOPOLOGY_ANCHOR_COMBINED_SUPPORT_WEIGHT: f64 = 3.0;
const COMBINED_TOPOLOGY_PROMOTE_MIN_COMBINED_SUPPORT: f64 = 4.0;
const COMBINED_TOPOLOGY_PROMOTE_MIN_ANCHOR_SUPPORT: f64 = 0.15;
const COMBINED_TOPOLOGY_PROMOTE_MIN_HARD_SUPPORT: usize = 2;
const COMBINED_TOPOLOGY_PROMOTE_MAX_HAMMING: f64 = 40.0;
const COMBINED_TOPOLOGY_PROMOTE_MAX_RESIDUAL: f64 = 8.0;
const COMBINED_TOPOLOGY_PROMOTE_MAX_ORIENTATION_RMS_DEGREES: f64 = 4.0;
const COMBINED_TOPOLOGY_PROMOTE_MAX_PAIR_DISTANCE_RMS: f64 = 3.5;
const COMBINED_TOPOLOGY_PROMOTE_MIN_INLIERS: usize = 3;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum SampleMode {
    Clustered,
    Grid,
    #[default]
    Random,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum DescriptorChoice {
    #[default]
    Random,
    Context,
    Hybrid,
    Profile,
    Structural,
}

fn descriptor_choice_name(value: DescriptorChoice) -> &'static str {
    match value {
        DescriptorChoice::Random => "random",
        DescriptorChoice::Context => "context",
        DescriptorChoice::Hybrid => "hybrid",
        DescriptorChoice::Profile => "profile",
        DescriptorChoice::Structural => "structural",
    }
}

impl From<DescriptorChoice> for DescriptorMode {
    fn from(value: DescriptorChoice) -> Self {
        match value {
            DescriptorChoice::Random => Self::Random,
            DescriptorChoice::Context => Self::Context,
            DescriptorChoice::Hybrid => Self::Hybrid,
            DescriptorChoice::Profile => Self::Profile,
            DescriptorChoice::Structural => Self::Structural,
        }
    }
}

fn sample_mode_name(value: SampleMode) -> &'static str {
    match value {
        SampleMode::Clustered => "clustered",
        SampleMode::Grid => "grid",
        SampleMode::Random => "random",
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum MosaicBenchmarkSuite {
    /// One deterministic case using supplied options plus a stable patch order.
    Configured,
    /// Core descriptor-only cases used to catch broad regressions.
    #[default]
    Core,
    /// Run the same deterministic random sampling case across descriptor modes.
    DescriptorModes,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicOptions {
    /// Fingerprint dataset directories or image files.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long)]
    patches: Option<usize>,
    #[arg(long, value_enum, default_value_t = SampleMode::Random)]
    sample_mode: SampleMode,
    /// Shared step size fallback for `grid` sampling.
    #[arg(long)]
    sample_step: Option<usize>,
    /// Horizontal step size in pixels for `grid` sampling.
    #[arg(long)]
    sample_step_x: Option<usize>,
    /// Vertical step size in pixels for `grid` sampling.
    #[arg(long)]
    sample_step_y: Option<usize>,
    #[arg(long, default_value_t = 24.0)]
    center_jitter: f64,
    #[arg(long, default_value_t = 25.0)]
    rotation_jitter: f64,
    #[arg(long, default_value_t = -180.0, allow_hyphen_values = true)]
    rotation_min: f64,
    #[arg(long, default_value_t = 180.0, allow_hyphen_values = true)]
    rotation_max: f64,
    #[arg(long, default_value_t = 1.0)]
    contrast: f64,
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    brightness: f64,
    #[arg(long, default_value_t = 0.0)]
    noise: f64,
    #[arg(long, default_value_t = 64)]
    patch_width: usize,
    #[arg(long, default_value_t = 80)]
    patch_height: usize,
    #[arg(long, default_value_t = 64)]
    max_features: usize,
    #[arg(long, default_value_t = 2)]
    nonmax_radius: usize,
    #[arg(long, value_enum, default_value_t = DescriptorChoice::Random)]
    descriptor_mode: DescriptorChoice,
    /// Legacy mode: allow enhanced frame pixels to validate descriptor matches.
    #[arg(long)]
    image_assisted: bool,
    /// Experimental: allow combined hard-topology plus anchored ridge-flow
    /// support to promote otherwise rejected descriptor-only edges.
    #[arg(long)]
    enable_combined_topology_promotion: bool,
    /// Deterministically permute sampled patches before stitching.
    #[arg(long)]
    patch_order_seed: Option<u64>,
    #[arg(long, default_value_t = 75.0)]
    min_response_pct: f64,
    #[arg(long, default_value_t = 0.18)]
    min_coherence: f64,
    #[arg(long, default_value_t = 10)]
    border: usize,
    #[arg(long)]
    no_foreground_mask: bool,
    /// Use only local contrast for foreground segmentation.
    #[arg(long)]
    no_ridge_foreground: bool,
    #[arg(long, default_value_t = 7)]
    foreground_radius: usize,
    #[arg(long, default_value_t = 3.0)]
    foreground_low_stddev: f64,
    #[arg(long, default_value_t = 12.0)]
    foreground_high_stddev: f64,
    #[arg(long, default_value_t = 2)]
    foreground_smooth_radius: usize,
    #[arg(long, default_value_t = 2)]
    foreground_erosion_radius: usize,
    #[arg(long, default_value_t = 0.15)]
    min_foreground_center: f64,
    #[arg(long, default_value_t = 0.25)]
    min_foreground_support: f64,
    #[arg(long, default_value_t = 84)]
    max_distance: usize,
    #[arg(long, default_value_t = 0.85)]
    ratio: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    mutual: bool,
    #[arg(long, default_value_t = 8.0)]
    ransac_error: f64,
    #[arg(long, default_value_t = 3.0)]
    max_orientation_rms_degrees: f64,
    #[arg(long, default_value_t = 1.25)]
    max_pair_distance_rms: f64,
    #[arg(long, default_value_t = 4.0)]
    corroboration_max_orientation_rms_degrees: f64,
    #[arg(long, default_value_t = 1.4)]
    corroboration_max_pair_distance_rms: f64,
    #[arg(long, default_value_t = 20.0)]
    spectral_weight: f64,
    #[arg(long, default_value_t = 0.8)]
    spectral_max_distance: f64,
    #[arg(long, default_value_t = 2)]
    edge_min_inliers: usize,
    #[arg(long, default_value_t = 3)]
    edge_base_min_inliers: usize,
    #[arg(long, default_value_t = 40.0)]
    edge_max_hamming: f64,
    #[arg(long, default_value_t = 4.5)]
    edge_max_residual: f64,
    #[arg(long, default_value_t = 8.0)]
    edge_min_spread: f64,
    #[arg(long, default_value_t = 40.0)]
    edge_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    edge_min_neighbor: f64,
    #[arg(long, default_value_t = 0.60)]
    edge_min_corr: f64,
    #[arg(long, default_value_t = 0.75)]
    edge_base_min_corr: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    edge_cycle_confirm: bool,
    #[arg(long, default_value_t = 2)]
    edge_cycle_min_inliers: usize,
    #[arg(long, default_value_t = 0.0)]
    edge_cycle_min_geometry: f64,
    #[arg(long, default_value_t = 0.0)]
    edge_cycle_min_neighbor: f64,
    #[arg(long, default_value_t = 8.0)]
    edge_cycle_angle_error: f64,
    #[arg(long, default_value_t = 12.0)]
    edge_cycle_translation_error: f64,
    #[arg(long)]
    no_promote_provisional: bool,
    #[arg(long, default_value_t = 2)]
    promote_min_inliers: usize,
    #[arg(long, default_value_t = 0.60)]
    promote_min_corr: f64,
    #[arg(long, default_value_t = 8.0)]
    promote_min_spread: f64,
    #[arg(long, default_value_t = 40.0)]
    promote_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    promote_min_neighbor: f64,
    #[arg(long, default_value_t = 6.0)]
    promote_angle_error: f64,
    #[arg(long, default_value_t = 8.0)]
    promote_translation_error: f64,
    #[arg(long)]
    expand_components: bool,
    #[arg(long)]
    no_expand_components: bool,
    #[arg(long, default_value_t = 2)]
    expand_min_support: usize,
    #[arg(long, default_value_t = 2)]
    expand_min_inliers: usize,
    #[arg(long, default_value_t = 3)]
    expand_strong_inliers: usize,
    #[arg(long, default_value_t = 1)]
    expand_min_strong_support: usize,
    #[arg(long, default_value_t = 8.0)]
    expand_min_spread: f64,
    #[arg(long, default_value_t = 64.0)]
    expand_max_hamming: f64,
    #[arg(long, default_value_t = 9_999.0)]
    expand_max_spectral: f64,
    #[arg(long, default_value_t = 40.0)]
    expand_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    expand_min_neighbor: f64,
    #[arg(long, default_value_t = 0.60)]
    expand_min_corr: f64,
    #[arg(long, default_value_t = 4.5)]
    expand_max_residual: f64,
    #[arg(long, default_value_t = 8.0)]
    expand_angle_error: f64,
    #[arg(long, default_value_t = 12.0)]
    expand_translation_error: f64,
    #[arg(long, default_value_t = 20.0)]
    expand_spectral_weight: f64,
    #[arg(long, default_value_t = 2)]
    ncc_step: usize,
    #[arg(long, default_value_t = 20)]
    ncc_min_pixels: usize,
    #[arg(long, default_value_t = 50.0)]
    ncc_weight: f64,
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    /// Accepted for compatibility; Rayon schedules work dynamically.
    #[arg(long, default_value_t = 8)]
    chunksize: usize,
    #[arg(long, default_value_t = 5.0)]
    audit_max_angle: f64,
    #[arg(long, default_value_t = 8.0)]
    audit_max_translation: f64,
    #[arg(long)]
    no_place_components: bool,
    /// Suppress feature, descriptor-bit, and spectral visualization sheets.
    #[arg(long)]
    no_descriptor_visuals: bool,
    #[arg(long)]
    descriptor_visuals: bool,
    #[arg(long, default_value_t = 32)]
    descriptor_visual_limit: usize,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicSimArgs {
    #[command(flatten)]
    options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-sim")]
    output_dir: PathBuf,
    #[arg(long)]
    identity: Option<String>,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    params: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBatchArgs {
    #[command(flatten)]
    options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-batch")]
    output_dir: PathBuf,
    #[arg(long)]
    identity: Vec<String>,
    #[arg(long, default_value_t = 10)]
    identities: usize,
    #[arg(long, default_value_t = 1)]
    batch_seed: u64,
    #[arg(long, default_value = "1,2,3")]
    seeds: String,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    params: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBenchmarkArgs {
    #[command(flatten)]
    options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-benchmark")]
    output_dir: PathBuf,
    #[arg(long)]
    identity: Vec<String>,
    #[arg(long, default_value_t = 3)]
    identities: usize,
    #[arg(long, default_value_t = 1)]
    batch_seed: u64,
    #[arg(long, default_value = "1,2,3")]
    seeds: String,
    #[arg(long, value_enum, default_value_t = MosaicBenchmarkSuite::Core)]
    suite: MosaicBenchmarkSuite,
    /// Number of independent benchmark runs to execute concurrently.
    #[arg(long, default_value_t = 1)]
    benchmark_jobs: usize,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    params: Option<PathBuf>,
    /// Write full per-run mosaic artifacts instead of only benchmark CSV/report.
    #[arg(long)]
    run_artifacts: bool,
    /// Optional aggregate gate: minimum edge precision across all benchmark runs.
    #[arg(long)]
    min_edge_precision: Option<f64>,
    /// Optional aggregate gate: minimum edge recall across all benchmark runs.
    #[arg(long)]
    min_edge_recall: Option<f64>,
    /// Optional aggregate gate: maximum bad accepted edges across all benchmark runs.
    #[arg(long)]
    max_bad_accepted_edges: Option<usize>,
    /// Optional macro gate: minimum mean recoverable component recall.
    #[arg(long)]
    min_recoverable_component_recall: Option<f64>,
    /// Optional macro gate: minimum mean reconstruction IoU.
    #[arg(long)]
    min_reconstruction_iou: Option<f64>,
    /// Optional macro gate: minimum mean qualified patch recall.
    #[arg(long)]
    min_qualified_patch_recall: Option<f64>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBaselineCompareArgs {
    /// Baseline mosaic-benchmark-summary.csv.
    #[arg(long)]
    baseline: PathBuf,
    /// Current mosaic-benchmark-summary.csv to compare.
    #[arg(long)]
    current: PathBuf,
    /// Directory for comparison CSV/report outputs.
    #[arg(long)]
    output_dir: PathBuf,
    /// Maximum allowed bad accepted edge increase, per run and aggregate.
    #[arg(long, default_value_t = 0)]
    max_bad_accepted_edge_increase: isize,
    /// Maximum allowed per-run edge precision drop.
    #[arg(long, default_value_t = 0.0)]
    max_edge_precision_drop: f64,
    /// Maximum allowed per-run edge recall drop.
    #[arg(long, default_value_t = 0.0)]
    max_edge_recall_drop: f64,
    /// Maximum allowed per-run recoverable component recall drop.
    #[arg(long, default_value_t = 0.0)]
    max_recoverable_component_recall_drop: f64,
    /// Maximum allowed per-run reconstruction IoU drop.
    #[arg(long, default_value_t = 0.0)]
    max_reconstruction_iou_drop: f64,
    /// Maximum allowed per-run qualified patch recall drop.
    #[arg(long, default_value_t = 0.0)]
    max_qualified_patch_recall_drop: f64,
    /// Treat graph signature changes as failures instead of diagnostics.
    #[arg(long)]
    fail_on_graph_signature_change: bool,
    /// Do not fail when a baseline run is absent from the current summary.
    #[arg(long)]
    allow_missing_runs: bool,
    /// Do not fail when current summary contains runs absent from the baseline.
    #[arg(long)]
    allow_new_runs: bool,
}

#[derive(Clone, Debug)]
struct SourceImage {
    path: PathBuf,
    identity: String,
}

#[derive(Clone)]
struct RawPatch {
    index: usize,
    name: String,
    identity: String,
    source_path: PathBuf,
    center_x: f64,
    center_y: f64,
    rotation_degrees: f64,
    image: GrayImage,
}

struct MosaicPatch {
    raw: RawPatch,
    foreground: GrayImage,
    foreground_coverage: f64,
    normalized: GrayImage,
    enhanced: GrayImage,
    gabor_visual: GrayImage,
    topology_binary: GrayImage,
    topology_endpoints: Vec<RidgeTopologyEndpoint>,
    topology: Vec<RidgeTopologyEvent>,
    topology_orientation: Vec<f64>,
    topology_coherence: Vec<f64>,
    features: Vec<Feature>,
}

struct SimulationResult {
    patches: Vec<MosaicPatch>,
    edges: Vec<MosaicEdge>,
    poses: Vec<Option<SimilarityTransform>>,
    ground_truth: Vec<SimilarityTransform>,
    coverage: CoverageMetrics,
    edge_audit: EdgeAuditMetrics,
    graph_signature: u64,
    runtime_seconds: f64,
}

#[derive(Clone)]
struct BenchmarkCase {
    name: String,
    options: MosaicOptions,
}

struct BenchmarkGateResult {
    name: &'static str,
    value: f64,
    threshold: f64,
    passed: bool,
}

#[derive(Clone)]
struct BenchmarkRunSpec {
    index: usize,
    total: usize,
    case: BenchmarkCase,
    identity: String,
    seed: u64,
    run_id: String,
    output: PathBuf,
}

#[derive(Clone)]
struct TopologyPromotionDiagnostic {
    case_name: String,
    run_id: String,
    identity: String,
    seed: u64,
    a: String,
    b: String,
    correct: bool,
    truth_overlap_ratio: f64,
    gt_angle_error_degrees: f64,
    gt_translation_error: f64,
    inliers: usize,
    average_hamming: f64,
    average_spectral: f64,
    residual_rms: f64,
    inlier_spread: f64,
    orientation_rms_degrees: f64,
    pair_distance_rms: f64,
    estimated_overlap_ratio: f64,
    neighbor_consistency: f64,
    neighbor_hits: usize,
    neighbor_total: usize,
    geometry_score: f64,
    score: f64,
    angle_degrees: f64,
    tx: f64,
    ty: f64,
    topology_support: usize,
    topology_weighted_support: usize,
    topology_combined_weighted_support: f64,
    ending_support: usize,
    bifurcation_support: usize,
    gap_support: usize,
    ordinary_endpoint_support: usize,
    anchor_descriptor_matches: usize,
    anchor_descriptor_weighted_support: f64,
}

#[derive(Clone, Debug)]
struct BenchmarkSummaryRecord {
    case_name: String,
    identity: String,
    seed: u64,
    run_id: String,
    graph_signature: String,
    bad_accepted_edges: isize,
    edge_precision: f64,
    edge_recall: f64,
    recoverable_component_recall: f64,
    reconstruction_iou: f64,
    qualified_patch_recall: f64,
}

#[derive(Clone, Debug)]
struct BenchmarkComparisonRow {
    key: String,
    status: String,
    baseline: Option<BenchmarkSummaryRecord>,
    current: Option<BenchmarkSummaryRecord>,
    bad_accepted_edge_delta: Option<isize>,
    edge_precision_delta: Option<f64>,
    edge_recall_delta: Option<f64>,
    recoverable_component_recall_delta: Option<f64>,
    reconstruction_iou_delta: Option<f64>,
    qualified_patch_recall_delta: Option<f64>,
    graph_signature_changed: bool,
    failures: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default)]
struct CoverageMetrics {
    source_capture_coverage: f64,
    source_placed_coverage: f64,
    recoverable_coverage: f64,
    reconstruction_iou: f64,
    placement_precision: f64,
    largest_component_foreground_ratio: f64,
    qualified_patches: usize,
    placed_qualified_patches: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct EdgeAuditMetrics {
    overlapping_pairs: usize,
    correct_accepted_edges: usize,
    bad_accepted_edges: usize,
    topology_promoted_edges: usize,
    correct_topology_promoted_edges: usize,
    bad_topology_promoted_edges: usize,
    topology_promotion_precision: f64,
    topology_promotion_recall_gain: f64,
    edge_precision: f64,
    edge_recall: f64,
    ground_truth_largest_component: usize,
    correct_largest_component: usize,
    recoverable_component_recall: f64,
}

pub fn run_sim_command(arguments: &MosaicSimArgs) -> AppResult<()> {
    validate_options(&arguments.options)?;
    let params = if let Some(params_path) = &arguments.params {
        Some(crate::stitch::StitchParams::from_file(params_path)?)
    } else {
        None
    };
    let result = run_simulation(
        &arguments.options,
        arguments.identity.as_deref(),
        arguments.seed,
        &arguments.output_dir,
        false,
        true,
        params.as_ref(),
    )?;
    println!(
        "mosaic simulation complete: {}",
        arguments.output_dir.display()
    );
    println!("patches: {}", result.patches.len());
    println!(
        "accepted edges: {}/{}",
        result.edges.iter().filter(|edge| edge.accepted).count(),
        result.edges.len()
    );
    println!(
        "components: {}",
        connected_components(result.patches.len(), &result.edges).len()
    );
    println!(
        "estimated patches: {}/{}",
        result.poses.iter().flatten().count(),
        result.patches.len()
    );
    println!(
        "source fingerprint coverage: captured={:.3} placed={:.3}",
        result.coverage.source_capture_coverage, result.coverage.source_placed_coverage
    );
    println!(
        "recoverable coverage: {:.3}",
        result.coverage.recoverable_coverage
    );
    println!("jobs: {}", arguments.options.jobs);
    println!("runtime_s: {:.2}", result.runtime_seconds);
    Ok(())
}

pub fn run_batch_command(arguments: &MosaicBatchArgs) -> AppResult<()> {
    validate_options(&arguments.options)?;
    let params = if let Some(params_path) = &arguments.params {
        Some(crate::stitch::StitchParams::from_file(params_path)?)
    } else {
        None
    };
    let seeds = parse_seeds(&arguments.seeds)?;
    let sources = discover_sources(&arguments.options.inputs)?;
    let mut identities = if arguments.identity.is_empty() {
        let mut values: Vec<_> = group_sources(&sources).into_keys().collect();
        values.sort();
        values.shuffle(&mut StdRng::seed_from_u64(arguments.batch_seed));
        values.truncate(arguments.identities);
        values
    } else {
        arguments.identity.clone()
    };
    identities.dedup();
    if identities.is_empty() || seeds.is_empty() {
        return Err("batch requires at least one identity and seed".into());
    }
    fs::create_dir_all(&arguments.output_dir)?;
    let mut rows = Vec::new();
    let total = identities.len() * seeds.len();
    for (run_index, (identity, seed)) in identities
        .iter()
        .flat_map(|identity| seeds.iter().map(move |seed| (identity, seed)))
        .enumerate()
    {
        let run_id = format!("{}__seed-{seed}", safe_name(identity));
        let output = arguments.output_dir.join(&run_id);
        println!(
            "[{}/{}] mosaic-batch {} seed={seed}",
            run_index + 1,
            total,
            identity
        );
        let result = run_simulation(
            &arguments.options,
            Some(identity),
            *seed,
            &output,
            true,
            true,
            params.as_ref(),
        )?;
        let row = summary_row(
            &run_id,
            identity,
            *seed,
            &output,
            &result,
            &arguments.options,
        );
        println!(
            "  accepted {}/{} bad={} estimated={}/{} largest={} runtime_s={:.2}",
            row.accepted_edges,
            row.pairwise_edges,
            row.bad_accepted_edges,
            row.estimated_patches,
            row.patches,
            row.largest_component,
            row.runtime_seconds
        );
        rows.push(row);
    }
    write_batch_outputs(
        &arguments.output_dir,
        &identities,
        &seeds,
        &rows,
        &arguments.options,
    )?;
    println!("mosaic batch complete: {}", arguments.output_dir.display());
    println!("runs: {}", rows.len());
    println!(
        "bad accepted edges total: {}",
        rows.iter().map(|row| row.bad_accepted_edges).sum::<usize>()
    );
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("mosaic-batch-summary.csv")
            .display()
    );
    Ok(())
}

pub fn run_benchmark_command(arguments: &MosaicBenchmarkArgs) -> AppResult<()> {
    validate_options(&arguments.options)?;
    if arguments.benchmark_jobs == 0 {
        return Err("benchmark-jobs must be positive".into());
    }
    let params = if let Some(params_path) = &arguments.params {
        Some(crate::stitch::StitchParams::from_file(params_path)?)
    } else {
        None
    };
    let seeds = parse_seeds(&arguments.seeds)?;
    let sources = discover_sources(&arguments.options.inputs)?;
    let identities = select_benchmark_identities(
        &sources,
        &arguments.identity,
        arguments.identities,
        arguments.batch_seed,
    );
    if identities.is_empty() || seeds.is_empty() {
        return Err("benchmark requires at least one identity and seed".into());
    }
    let cases = benchmark_cases(arguments.suite, &arguments.options);
    fs::create_dir_all(&arguments.output_dir)?;
    let run_specs = benchmark_run_specs(&arguments.output_dir, &cases, &identities, &seeds);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(arguments.benchmark_jobs)
        .build()?;
    let mut indexed_rows = pool.install(|| {
        run_specs
            .par_iter()
            .map(|spec| run_benchmark_spec(spec, arguments.run_artifacts, params.as_ref()))
            .collect::<AppResult<Vec<_>>>()
    })?;
    indexed_rows.sort_by_key(|(index, _, _, _)| *index);
    let mut promotion_diagnostics = Vec::new();
    let rows = indexed_rows
        .into_iter()
        .map(|(_, case, row, diagnostics)| {
            promotion_diagnostics.extend(diagnostics);
            (case, row)
        })
        .collect::<Vec<_>>();
    let gates = benchmark_gate_results(arguments, &rows);
    write_benchmark_outputs(
        &arguments.output_dir,
        arguments.suite,
        &identities,
        &seeds,
        &cases,
        &rows,
        &promotion_diagnostics,
        &gates,
        arguments.run_artifacts,
        arguments.benchmark_jobs,
    )?;
    let failed_gates = gates.iter().filter(|gate| !gate.passed).count();
    println!(
        "mosaic benchmark complete: {}",
        arguments.output_dir.display()
    );
    println!("runs: {}", rows.len());
    println!("failed gates: {failed_gates}");
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("mosaic-benchmark-summary.csv")
            .display()
    );
    if failed_gates > 0 {
        return Err(format!("{failed_gates} mosaic benchmark gate(s) failed").into());
    }
    Ok(())
}

pub fn run_baseline_compare_command(arguments: &MosaicBaselineCompareArgs) -> AppResult<()> {
    fs::create_dir_all(&arguments.output_dir)?;
    let baseline = read_benchmark_summary(&arguments.baseline)?;
    let current = read_benchmark_summary(&arguments.current)?;
    let comparisons = compare_benchmark_summaries(arguments, &baseline, &current);
    write_baseline_compare_outputs(&arguments.output_dir, arguments, &comparisons)?;
    let failures = comparisons
        .iter()
        .filter(|comparison| !comparison.failures.is_empty())
        .count();
    println!(
        "compared {} baseline run(s) with {} current run(s): {} failed",
        baseline.len(),
        current.len(),
        failures
    );
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("mosaic-baseline-comparison.csv")
            .display()
    );
    if failures > 0 {
        return Err(format!("{failures} benchmark comparison row(s) failed").into());
    }
    Ok(())
}

fn benchmark_run_specs(
    output_dir: &Path,
    cases: &[BenchmarkCase],
    identities: &[String],
    seeds: &[u64],
) -> Vec<BenchmarkRunSpec> {
    let total = cases.len() * identities.len() * seeds.len();
    let mut specs = Vec::with_capacity(total);
    for case in cases {
        for identity in identities {
            for seed in seeds {
                let run_id = format!(
                    "{}__{}__seed-{seed}",
                    safe_name(&case.name),
                    safe_name(identity)
                );
                specs.push(BenchmarkRunSpec {
                    index: specs.len(),
                    total,
                    case: case.clone(),
                    identity: identity.clone(),
                    seed: *seed,
                    output: output_dir.join(&run_id),
                    run_id,
                });
            }
        }
    }
    specs
}

fn run_benchmark_spec(
    spec: &BenchmarkRunSpec,
    run_artifacts: bool,
    params: Option<&crate::stitch::StitchParams>,
) -> AppResult<(
    usize,
    BenchmarkCase,
    SummaryRow,
    Vec<TopologyPromotionDiagnostic>,
)> {
    println!(
        "[{}/{}] mosaic-benchmark {} {} seed={}",
        spec.index + 1,
        spec.total,
        spec.case.name,
        spec.identity,
        spec.seed
    );
    let result = run_simulation(
        &spec.case.options,
        Some(&spec.identity),
        spec.seed,
        &spec.output,
        true,
        run_artifacts,
        params,
    )?;
    let row = summary_row(
        &spec.run_id,
        &spec.identity,
        spec.seed,
        &spec.output,
        &result,
        &spec.case.options,
    );
    let promotion_diagnostics = topology_promotion_diagnostics(
        &result,
        &spec.case.options,
        &spec.case.name,
        &spec.run_id,
        &spec.identity,
        spec.seed,
    );
    println!(
        "  [{}] precision={:.3} recall={:.3} bad={} estimated={}/{} largest={} runtime_s={:.2}",
        spec.run_id,
        row.edge_precision,
        row.edge_recall,
        row.bad_accepted_edges,
        row.estimated_patches,
        row.patches,
        row.largest_component,
        row.runtime_seconds
    );
    Ok((spec.index, spec.case.clone(), row, promotion_diagnostics))
}

fn select_benchmark_identities(
    sources: &[SourceImage],
    explicit: &[String],
    limit: usize,
    batch_seed: u64,
) -> Vec<String> {
    let mut identities = if explicit.is_empty() {
        let mut values: Vec<_> = group_sources(sources).into_keys().collect();
        values.sort();
        values.shuffle(&mut StdRng::seed_from_u64(batch_seed));
        values.truncate(limit);
        values
    } else {
        explicit.to_vec()
    };
    identities.dedup();
    identities
}

fn benchmark_cases(suite: MosaicBenchmarkSuite, base: &MosaicOptions) -> Vec<BenchmarkCase> {
    match suite {
        MosaicBenchmarkSuite::Configured => vec![BenchmarkCase {
            name: "configured".to_owned(),
            options: configured_benchmark_options(base),
        }],
        MosaicBenchmarkSuite::Core => vec![
            BenchmarkCase {
                name: "random-hybrid".to_owned(),
                options: benchmark_case_options(
                    base,
                    Some(SampleMode::Random),
                    Some(DescriptorChoice::Hybrid),
                    base.patches.or(Some(20)),
                    0,
                ),
            },
            BenchmarkCase {
                name: "random-structural".to_owned(),
                options: benchmark_case_options(
                    base,
                    Some(SampleMode::Random),
                    Some(DescriptorChoice::Structural),
                    base.patches.or(Some(20)),
                    1,
                ),
            },
            BenchmarkCase {
                name: "grid-hybrid".to_owned(),
                options: benchmark_case_options(
                    base,
                    Some(SampleMode::Grid),
                    Some(DescriptorChoice::Hybrid),
                    base.patches.or(Some(20)),
                    2,
                ),
            },
        ],
        MosaicBenchmarkSuite::DescriptorModes => [
            DescriptorChoice::Random,
            DescriptorChoice::Context,
            DescriptorChoice::Hybrid,
            DescriptorChoice::Profile,
            DescriptorChoice::Structural,
        ]
        .iter()
        .enumerate()
        .map(|(index, descriptor_mode)| BenchmarkCase {
            name: format!("random-{}", descriptor_choice_name(*descriptor_mode)),
            options: benchmark_case_options(
                base,
                Some(SampleMode::Random),
                Some(*descriptor_mode),
                base.patches.or(Some(20)),
                index as u64,
            ),
        })
        .collect(),
    }
}

fn configured_benchmark_options(base: &MosaicOptions) -> MosaicOptions {
    let mut options = base.clone();
    if options.patch_order_seed.is_none() {
        options.patch_order_seed = Some(0xB3A5_EED0_u64);
    }
    options
}

fn benchmark_case_options(
    base: &MosaicOptions,
    sample_mode: Option<SampleMode>,
    descriptor_mode: Option<DescriptorChoice>,
    patches: Option<usize>,
    order_offset: u64,
) -> MosaicOptions {
    let mut options = base.clone();
    if let Some(sample_mode) = sample_mode {
        options.sample_mode = sample_mode;
    }
    if let Some(descriptor_mode) = descriptor_mode {
        options.descriptor_mode = descriptor_mode;
    }
    if let Some(patches) = patches {
        options.patches = Some(patches);
    }
    options.image_assisted = false;
    options.no_descriptor_visuals = true;
    options.descriptor_visuals = false;
    if options.patch_order_seed.is_none() {
        options.patch_order_seed = Some(0xB3A5_EED0_u64 + order_offset);
    }
    options
}

fn benchmark_gate_results(
    arguments: &MosaicBenchmarkArgs,
    rows: &[(BenchmarkCase, SummaryRow)],
) -> Vec<BenchmarkGateResult> {
    let mut gates = Vec::new();
    let correct_total = rows
        .iter()
        .map(|(_, row)| row.correct_accepted_edges)
        .sum::<usize>();
    let bad_total = rows
        .iter()
        .map(|(_, row)| row.bad_accepted_edges)
        .sum::<usize>();
    let overlapping_total = rows
        .iter()
        .map(|(_, row)| row.overlapping_pairs)
        .sum::<usize>();
    if let Some(threshold) = arguments.min_edge_precision {
        let value = safe_ratio(correct_total as f64, (correct_total + bad_total) as f64);
        gates.push(BenchmarkGateResult {
            name: "min_edge_precision",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.min_edge_recall {
        let value = safe_ratio(correct_total as f64, overlapping_total as f64);
        gates.push(BenchmarkGateResult {
            name: "min_edge_recall",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.max_bad_accepted_edges {
        let value = bad_total as f64;
        gates.push(BenchmarkGateResult {
            name: "max_bad_accepted_edges",
            value,
            threshold: threshold as f64,
            passed: bad_total <= threshold,
        });
    }
    if let Some(threshold) = arguments.min_recoverable_component_recall {
        let value = rows
            .iter()
            .map(|(_, row)| row.recoverable_component_recall)
            .sum::<f64>()
            / rows.len().max(1) as f64;
        gates.push(BenchmarkGateResult {
            name: "min_recoverable_component_recall",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.min_reconstruction_iou {
        let value = rows
            .iter()
            .map(|(_, row)| row.coverage.reconstruction_iou)
            .sum::<f64>()
            / rows.len().max(1) as f64;
        gates.push(BenchmarkGateResult {
            name: "min_reconstruction_iou",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    if let Some(threshold) = arguments.min_qualified_patch_recall {
        let value = rows
            .iter()
            .map(|(_, row)| {
                safe_ratio(
                    row.coverage.placed_qualified_patches as f64,
                    row.coverage.qualified_patches as f64,
                )
            })
            .sum::<f64>()
            / rows.len().max(1) as f64;
        gates.push(BenchmarkGateResult {
            name: "min_qualified_patch_recall",
            value,
            threshold,
            passed: value >= threshold,
        });
    }
    gates
}

fn validate_options(options: &MosaicOptions) -> AppResult<()> {
    if options.patch_width == 0 || options.patch_height == 0 {
        return Err("patch dimensions must be positive".into());
    }
    if options.jobs == 0 || options.chunksize == 0 {
        return Err("jobs and chunksize must be positive".into());
    }
    if !options.max_orientation_rms_degrees.is_finite()
        || options.max_orientation_rms_degrees <= 0.0
        || !options.max_pair_distance_rms.is_finite()
        || options.max_pair_distance_rms <= 0.0
        || !options
            .corroboration_max_orientation_rms_degrees
            .is_finite()
        || options.corroboration_max_orientation_rms_degrees <= 0.0
        || !options.corroboration_max_pair_distance_rms.is_finite()
        || options.corroboration_max_pair_distance_rms <= 0.0
    {
        return Err("descriptor geometry thresholds must be finite and positive".into());
    }
    if let Some(patches) = options.patches {
        let minimum = if matches!(options.sample_mode, SampleMode::Grid) {
            1
        } else {
            2
        };
        if patches < minimum {
            return Err(format!("patch count must be at least {minimum}").into());
        }
    }
    if matches!(options.sample_mode, SampleMode::Grid)
        && (options.sample_step_x() == 0 || options.sample_step_y() == 0)
    {
        return Err("grid sample steps must be positive".into());
    }
    if matches!(options.sample_mode, SampleMode::Random)
        && options.rotation_max <= options.rotation_min
    {
        return Err("rotation-max must be greater than rotation-min".into());
    }
    Ok(())
}

fn run_simulation(
    options: &MosaicOptions,
    identity: Option<&str>,
    seed: u64,
    output_dir: &Path,
    batch_defaults: bool,
    write_outputs: bool,
    params: Option<&crate::stitch::StitchParams>,
) -> AppResult<SimulationResult> {
    let started = Instant::now();
    fs::create_dir_all(output_dir)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.jobs)
        .build()?;
    let sources = discover_sources(&options.inputs)?;
    let source = choose_source(&sources, identity, seed)?;
    let source_image = load_source(&source.path)?;
    let mut raw = sample_patches(options, &source, &source_image, seed)?;
    if let Some(order_seed) = options.patch_order_seed {
        raw.shuffle(&mut StdRng::seed_from_u64(order_seed));
        for (index, patch) in raw.iter_mut().enumerate() {
            patch.index = index;
        }
    }
    let feature_config = feature_config(options);
    let patches: Vec<_> = pool.install(|| {
        raw.into_par_iter()
            .map(|raw| {
                let extraction = extract_features(&raw.image, feature_config)?;
                Ok(MosaicPatch {
                    raw,
                    foreground: extraction.foreground,
                    foreground_coverage: extraction.foreground_coverage,
                    normalized: extraction.normalized,
                    enhanced: extraction.gabor,
                    gabor_visual: extraction.gabor_masked,
                    topology_binary: extraction.topology_binary,
                    topology_endpoints: extraction.topology_endpoints,
                    topology: extraction.topology,
                    topology_orientation: extraction.topology_orientation,
                    topology_coherence: extraction.topology_coherence,
                    features: extraction.features,
                })
            })
            .collect::<Result<Vec<_>, finger_bio_core::FeatureError>>()
    })?;

    let measurement = if let Some(p) = params {
        p.to_measurement_config()
    } else {
        measurement_config(options)
    };
    let pairs: Vec<_> = (0..patches.len())
        .flat_map(|first| (first + 1..patches.len()).map(move |second| (first, second)))
        .collect();
    let mut edges: Vec<_> = pool.install(|| {
        pairs
            .par_iter()
            .map(|(first, second)| {
                let (first, second) = if patches[*first].raw.name <= patches[*second].raw.name {
                    (*first, *second)
                } else {
                    (*second, *first)
                };
                if options.image_assisted {
                    measure_mosaic_edge(
                        PatchEvidence {
                            index: first,
                            enhanced_image: &patches[first].enhanced,
                            foreground: &patches[first].foreground,
                            features: &patches[first].features,
                        },
                        PatchEvidence {
                            index: second,
                            enhanced_image: &patches[second].enhanced,
                            foreground: &patches[second].foreground,
                            features: &patches[second].features,
                        },
                        measurement,
                    )
                } else {
                    measure_descriptor_edge(
                        DescriptorEvidence {
                            index: first,
                            dimensions: patches[first].raw.image.dimensions(),
                            features: &patches[first].features,
                        },
                        DescriptorEvidence {
                            index: second,
                            dimensions: patches[second].raw.image.dimensions(),
                            features: &patches[second].features,
                        },
                        measurement,
                    )
                }
            })
            .collect()
    });
    apply_edge_acceptance(
        patches.len(),
        &mut edges,
        if let Some(p) = params {
            p.to_acceptance_config()
        } else {
            acceptance_config(options, batch_defaults)
        },
    );
    if options.enable_combined_topology_promotion {
        apply_combined_topology_promotion(&patches, &mut edges, measurement);
    }
    let ground_truth: Vec<_> = patches
        .iter()
        .map(|patch| patch_to_source_transform(&patch.raw, options))
        .collect();
    let poses = build_poses(
        &patches,
        &edges,
        &ground_truth,
        !options.no_place_components,
    );
    let coverage = coverage_metrics(
        &source_image,
        &patches,
        &poses,
        &ground_truth,
        &edges,
        options,
    );
    let edge_audit = edge_audit_metrics(&patches, &edges, &ground_truth, options);
    let graph_signature = graph_signature(&patches, &edges);
    let result = SimulationResult {
        patches,
        edges,
        poses,
        ground_truth,
        coverage,
        edge_audit,
        graph_signature,
        runtime_seconds: started.elapsed().as_secs_f64(),
    };
    if write_outputs {
        write_run_outputs(output_dir, &result, options, batch_defaults)?;
    }
    Ok(result)
}

fn feature_config(options: &MosaicOptions) -> FeatureConfig {
    FeatureConfig {
        max_features: options.max_features,
        min_response_percentile: options.min_response_pct,
        min_coherence: options.min_coherence,
        border: options.border,
        nonmax_radius: options.nonmax_radius,
        descriptor_mode: options.descriptor_mode.into(),
        topology_polarity: Default::default(),
        foreground: ForegroundConfig {
            enabled: !options.no_foreground_mask,
            ridge_filter: !options.no_ridge_foreground,
            radius: options.foreground_radius,
            low_stddev: options.foreground_low_stddev,
            high_stddev: options.foreground_high_stddev,
            smooth_radius: options.foreground_smooth_radius,
            erosion_radius: options.foreground_erosion_radius,
            min_center_confidence: options.min_foreground_center,
            min_descriptor_support: options.min_foreground_support,
        },
    }
}

fn measurement_config(options: &MosaicOptions) -> EdgeMeasurementConfig {
    EdgeMeasurementConfig {
        matching: MatchConfig {
            max_distance: options.max_distance,
            ratio: options.ratio,
            mutual: options.mutual,
            spectral_weight: options.spectral_weight,
            spectral_max_distance: options.spectral_max_distance,
        },
        ransac_error: options.ransac_error,
        min_inliers: options.edge_min_inliers,
        max_hamming: options.edge_max_hamming,
        max_residual: options.edge_max_residual,
        min_spread: options.edge_min_spread,
        min_geometry: options.edge_min_geometry,
        min_neighbor: options.edge_min_neighbor,
        min_correlation: options.edge_min_corr,
        expansion_min_inliers: options.expand_min_inliers,
        expansion_max_hamming: options.expand_max_hamming,
        expansion_max_spectral: options.expand_max_spectral,
        expansion_max_residual: options.expand_max_residual,
        expansion_min_spread: options.expand_min_spread,
        expansion_min_geometry: options.expand_min_geometry,
        expansion_min_neighbor: options.expand_min_neighbor,
        ncc_step: options.ncc_step,
        ncc_min_pixels: options.ncc_min_pixels,
        ncc_weight: options.ncc_weight,
        max_orientation_rms_degrees: options.max_orientation_rms_degrees,
        max_pair_distance_rms: options.max_pair_distance_rms,
        corroboration_max_orientation_rms_degrees: options
            .corroboration_max_orientation_rms_degrees,
        corroboration_max_pair_distance_rms: options.corroboration_max_pair_distance_rms,
        ..EdgeMeasurementConfig::default()
    }
}

fn acceptance_config(options: &MosaicOptions, batch_defaults: bool) -> EdgeAcceptanceConfig {
    EdgeAcceptanceConfig {
        base_min_inliers: options.edge_base_min_inliers,
        base_min_correlation: options.edge_base_min_corr,
        min_geometry: options.edge_min_geometry,
        min_neighbor: options.edge_min_neighbor,
        cycle_confirm: options.edge_cycle_confirm,
        cycle_min_inliers: options.edge_cycle_min_inliers,
        cycle_min_geometry: options.edge_cycle_min_geometry,
        cycle_min_neighbor: options.edge_cycle_min_neighbor,
        cycle_angle_error_degrees: options.edge_cycle_angle_error,
        cycle_translation_error: options.edge_cycle_translation_error,
        promote_provisional: !options.no_promote_provisional,
        promote_min_inliers: options.promote_min_inliers,
        promote_min_correlation: options.promote_min_corr,
        promote_min_spread: options.promote_min_spread,
        promote_min_geometry: options.promote_min_geometry,
        promote_min_neighbor: options.promote_min_neighbor,
        promote_angle_error_degrees: options.promote_angle_error,
        promote_translation_error: options.promote_translation_error,
        expand_components: !options.no_expand_components
            && (options.expand_components || batch_defaults),
        expand_min_support: options.expand_min_support,
        expand_min_inliers: options.expand_min_inliers,
        expand_strong_inliers: options.expand_strong_inliers,
        expand_min_strong_support: options.expand_min_strong_support,
        expand_min_spread: options.expand_min_spread,
        expand_max_hamming: options.expand_max_hamming,
        expand_max_spectral: options.expand_max_spectral,
        expand_min_geometry: options.expand_min_geometry,
        expand_min_neighbor: options.expand_min_neighbor,
        expand_min_correlation: options.expand_min_corr,
        expand_max_residual: options.expand_max_residual,
        expand_angle_error_degrees: options.expand_angle_error,
        expand_translation_error: options.expand_translation_error,
        expand_spectral_weight: options.expand_spectral_weight,
        ncc_min_pixels: options.ncc_min_pixels,
        ..EdgeAcceptanceConfig::default()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TopologyAnchorKind {
    Ending,
    Bifurcation,
}

#[derive(Clone)]
struct TopologyAnchorDescriptor {
    frame: usize,
    kind: TopologyAnchorKind,
    x: f64,
    y: f64,
    reference_direction: f64,
    confidence: f64,
    branch_directions: Vec<f64>,
    cells: Vec<RidgeFlowCell>,
}

#[derive(Clone)]
struct RidgeFlowCell {
    relative_orientation: f64,
    coherence: f64,
    valid: bool,
}

#[derive(Default)]
struct AnchorDescriptorSupport {
    matches: Vec<AnchorDescriptorMatch>,
    weighted_support: f64,
}

struct AnchorDescriptorMatch {
    first: usize,
    second: usize,
    position_error: f64,
    score: f64,
}

#[derive(Default)]
struct EndpointTopologySupport {
    ordinary_support: usize,
}

struct TopologyHypothesisStats {
    topology_support: usize,
    topology_weighted_support: usize,
    topology_combined_weighted_support: f64,
    ending_support: usize,
    bifurcation_support: usize,
    gap_support: usize,
    ordinary_endpoint_support: usize,
    anchor_descriptor_matches: usize,
    anchor_descriptor_weighted_support: f64,
}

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

fn apply_combined_topology_promotion(
    patches: &[MosaicPatch],
    edges: &mut [MosaicEdge],
    measurement: EdgeMeasurementConfig,
) {
    let anchor_descriptors = topology_anchor_descriptors(patches);
    let anchors_by_patch = topology_anchors_by_patch(patches.len(), &anchor_descriptors);
    for edge in edges {
        if edge.accepted || !combined_topology_promotion_descriptor_gate(edge) {
            continue;
        }
        if let Some(candidate) = best_combined_topology_promotion_candidate(
            patches,
            &anchors_by_patch,
            edge,
            measurement,
        ) {
            apply_topology_promotion_candidate(edge, &candidate);
        }
    }
}

fn best_combined_topology_promotion_candidate(
    patches: &[MosaicPatch],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    edge: &MosaicEdge,
    measurement: EdgeMeasurementConfig,
) -> Option<TopologyPromotionCandidate> {
    let selected_stats =
        topology_hypothesis_stats(patches, anchors_by_patch, edge.a, edge.b, edge.transform_ab);
    if !combined_topology_support_promotes(&selected_stats) {
        return None;
    }
    let mut best = Some(topology_promotion_candidate_from_edge(edge, selected_stats));

    let tentative = match_features(
        &patches[edge.a].features,
        &patches[edge.b].features,
        measurement.matching,
    );
    let ransac = ransac_similarity(
        &patches[edge.a].features,
        &patches[edge.b].features,
        &tentative,
        measurement.ransac_error,
    );
    for hypothesis in &ransac.hypotheses {
        let Some(candidate) = topology_promotion_candidate_from_hypothesis(
            patches,
            anchors_by_patch,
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
    patches: &[MosaicPatch],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    edge: &MosaicEdge,
    hypothesis: &RansacHypothesis,
    measurement: EdgeMeasurementConfig,
) -> Option<TopologyPromotionCandidate> {
    if hypothesis.inliers.is_empty() {
        return None;
    }
    let first = &patches[edge.a].features;
    let second = &patches[edge.b].features;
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
    let dimensions = patches[edge.a].raw.image.dimensions();
    let overlap_ratio =
        patch_overlap_ratio(dimensions.width, dimensions.height, hypothesis.transform, 4);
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
        patches,
        anchors_by_patch,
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

fn topology_hypothesis_stats(
    patches: &[MosaicPatch],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
) -> TopologyHypothesisStats {
    let (ending, bifurcation, gap) = topology_transform_support(
        &patches[first].topology,
        &patches[second].topology,
        transform,
        5.0,
    );
    let endpoint_support = endpoint_topology_transform_support(
        &patches[first].topology_endpoints,
        &patches[second].topology_endpoints,
        transform,
        5.0,
        35.0_f64.to_radians(),
    );
    let anchor_support = topology_anchor_transform_support(
        &anchors_by_patch[first],
        &anchors_by_patch[second],
        transform,
        6.0,
        45.0_f64.to_radians(),
        35.0_f64.to_radians(),
    );
    let topology_weighted_support =
        ending + endpoint_support.ordinary_support + bifurcation * 3 + gap * 2;
    let topology_combined_weighted_support = topology_weighted_support as f64
        + anchor_support.weighted_support * TOPOLOGY_ANCHOR_COMBINED_SUPPORT_WEIGHT;
    TopologyHypothesisStats {
        topology_support: ending + bifurcation + gap + endpoint_support.ordinary_support,
        topology_weighted_support,
        topology_combined_weighted_support,
        ending_support: ending,
        bifurcation_support: bifurcation,
        gap_support: gap,
        ordinary_endpoint_support: endpoint_support.ordinary_support,
        anchor_descriptor_matches: anchor_support.matches.len(),
        anchor_descriptor_weighted_support: anchor_support.weighted_support,
    }
}

fn topology_transform_support(
    first: &[RidgeTopologyEvent],
    second: &[RidgeTopologyEvent],
    transform: SimilarityTransform,
    max_position_error: f64,
) -> (usize, usize, usize) {
    let mut used = vec![false; second.len()];
    let mut ending = 0;
    let mut bifurcation = 0;
    let mut gap = 0;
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
        let Some((index, _)) = candidate else {
            continue;
        };
        used[index] = true;
        match event.kind {
            RidgeTopologyKind::Ending => ending += 1,
            RidgeTopologyKind::Bifurcation => bifurcation += 1,
            RidgeTopologyKind::Gap => gap += 1,
        }
    }
    (ending, bifurcation, gap)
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

fn topology_anchor_descriptors(patches: &[MosaicPatch]) -> Vec<TopologyAnchorDescriptor> {
    let mut descriptors = Vec::new();
    for (patch_index, patch) in patches.iter().enumerate() {
        for event in &patch.topology {
            let kind = match event.kind {
                RidgeTopologyKind::Ending => TopologyAnchorKind::Ending,
                RidgeTopologyKind::Bifurcation => TopologyAnchorKind::Bifurcation,
                RidgeTopologyKind::Gap => continue,
            };
            descriptors.push(build_topology_anchor_descriptor(
                patch,
                patch_index,
                kind,
                event.x,
                event.y,
                event.directions.first().copied().unwrap_or(0.0),
                event.confidence,
                event.directions.clone(),
            ));
        }
    }
    descriptors
}

fn topology_anchors_by_patch(
    patch_count: usize,
    descriptors: &[TopologyAnchorDescriptor],
) -> Vec<Vec<TopologyAnchorDescriptor>> {
    let mut by_patch = vec![Vec::new(); patch_count];
    for descriptor in descriptors {
        by_patch[descriptor.frame].push(descriptor.clone());
    }
    by_patch
}

fn build_topology_anchor_descriptor(
    patch: &MosaicPatch,
    patch_index: usize,
    kind: TopologyAnchorKind,
    x: f64,
    y: f64,
    reference_direction: f64,
    confidence: f64,
    branch_directions: Vec<f64>,
) -> TopologyAnchorDescriptor {
    let dimensions = patch.raw.image.dimensions();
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
                && rounded_x < dimensions.width as isize
                && rounded_y < dimensions.height as isize;
            if !valid {
                cells.push(RidgeFlowCell {
                    relative_orientation: 0.0,
                    coherence: 0.0,
                    valid: false,
                });
                continue;
            }
            let index = rounded_y as usize * dimensions.width + rounded_x as usize;
            let coherence = patch.topology_coherence[index];
            let orientation = patch.topology_orientation[index];
            let relative_orientation = (orientation - reference_direction).rem_euclid(PI);
            let hard_ridge = patch.topology_binary.pixels()[index] > 0;
            cells.push(RidgeFlowCell {
                relative_orientation,
                coherence,
                valid: hard_ridge && coherence >= 0.05,
            });
        }
    }
    TopologyAnchorDescriptor {
        frame: patch_index,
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
        direction_set_error(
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
            candidates.push((
                first_index,
                second_index,
                endpoint.class,
                endpoint.confidence.max(0.0) * other.confidence.max(0.0),
                position_error,
                direction_error,
            ));
        }
    }
    candidates.sort_by(|left, right| {
        left.4
            .total_cmp(&right.4)
            .then_with(|| left.5.total_cmp(&right.5))
            .then_with(|| right.3.total_cmp(&left.3))
    });
    let mut used_first = vec![false; first.len()];
    let mut used_second = vec![false; second.len()];
    let mut ordinary_support = 0;
    for (first_index, second_index, class, _, _, _) in candidates {
        if used_first[first_index] || used_second[second_index] {
            continue;
        }
        used_first[first_index] = true;
        used_second[second_index] = true;
        if class == RidgeEndpointClass::Ordinary {
            ordinary_support += 1;
        }
    }
    EndpointTopologySupport { ordinary_support }
}

fn direction_set_error(first: &[f64], second: &[f64], transform_angle: f64) -> f64 {
    if first.len() != second.len() || first.is_empty() {
        return PI;
    }
    let transformed = first
        .iter()
        .map(|direction| direction + transform_angle)
        .collect::<Vec<_>>();
    let mut used = vec![false; second.len()];
    direction_assignment_error(&transformed, second, &mut used, 0, 0.0).sqrt()
        / (first.len() as f64).sqrt()
}

fn direction_assignment_error(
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
        best = best.min(direction_assignment_error(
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

fn discover_sources(inputs: &[PathBuf]) -> AppResult<Vec<SourceImage>> {
    let mut paths = Vec::new();
    for input in inputs {
        collect_images(input, &mut paths)?;
    }
    paths.sort();
    paths.dedup();
    Ok(paths
        .into_iter()
        .map(|path| {
            let dataset = path
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .unwrap_or("dataset");
            SourceImage {
                identity: identity_from_path(dataset, &path),
                path,
            }
        })
        .collect())
}

fn collect_images(path: &Path, output: &mut Vec<PathBuf>) -> AppResult<()> {
    if path.is_file() {
        if is_image(path) {
            output.push(path.to_path_buf());
        }
    } else if path.is_dir() {
        for entry in fs::read_dir(path)? {
            collect_images(&entry?.path(), output)?;
        }
    }
    Ok(())
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("tif" | "tiff" | "bmp" | "png" | "jpg" | "jpeg" | "pgm")
    )
}

fn identity_from_path(dataset: &str, path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("unknown");
    let parts: Vec<_> = stem.split('_').collect();
    let finger = match parts.as_slice() {
        [finger, _] => (*finger).to_owned(),
        [subject, finger, ..] => format!("{subject}_{finger}"),
        _ => stem.to_owned(),
    };
    format!("{dataset}:{finger}")
}

fn group_sources(sources: &[SourceImage]) -> HashMap<String, Vec<SourceImage>> {
    let mut grouped: HashMap<String, Vec<SourceImage>> = HashMap::new();
    for source in sources {
        grouped
            .entry(source.identity.clone())
            .or_default()
            .push(source.clone());
    }
    grouped
}

fn choose_source(
    sources: &[SourceImage],
    identity: Option<&str>,
    seed: u64,
) -> AppResult<SourceImage> {
    let grouped = group_sources(sources);
    let selected_identity = if let Some(identity) = identity {
        identity.to_owned()
    } else {
        let mut identities: Vec<_> = grouped.keys().cloned().collect();
        identities.sort();
        identities.shuffle(&mut StdRng::seed_from_u64(seed));
        identities
            .into_iter()
            .next()
            .ok_or("no fingerprint images found")?
    };
    grouped
        .get(&selected_identity)
        .and_then(|images| images.first())
        .cloned()
        .ok_or_else(|| format!("identity not found: {selected_identity}").into())
}

fn load_source(path: &Path) -> AppResult<GrayImage> {
    if path
        .extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("pgm"))
    {
        return Ok(GrayImage::from_pgm(&fs::read(path)?)?);
    }
    let decoded = image::open(path)?.to_luma8();
    let dimensions = ImageDimensions {
        width: decoded.width() as usize,
        height: decoded.height() as usize,
    };
    Ok(GrayImage::new(dimensions, decoded.into_raw())?)
}

fn sample_patches(
    options: &MosaicOptions,
    source: &SourceImage,
    image: &GrayImage,
    seed: u64,
) -> AppResult<Vec<RawPatch>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let grid_positions = if matches!(options.sample_mode, SampleMode::Grid) {
        Some(grid_centers(options, image)?)
    } else {
        None
    };
    let patch_count = options.patch_count(grid_positions.as_deref());
    let diagonal = (options.patch_width as f64).hypot(options.patch_height as f64);
    let margin = (diagonal / 2.0
        + if matches!(options.sample_mode, SampleMode::Clustered) {
            options.center_jitter
        } else {
            0.0
        }
        + 4.0)
        .ceil();
    if image.width() as f64 <= margin * 2.0 || image.height() as f64 <= margin * 2.0 {
        return Err(format!(
            "source {} is too small for requested patches",
            source.path.display()
        )
        .into());
    }
    let base = valid_center(image, margin, &mut rng);
    let noise = (options.noise > 0.0)
        .then(|| Normal::new(0.0, options.noise))
        .transpose()?;
    let mut patches = Vec::with_capacity(patch_count);
    for index in 0..patch_count {
        let (center_x, center_y, rotation_degrees) = match options.sample_mode {
            SampleMode::Clustered => (
                base.0 + rng.gen_range(-options.center_jitter..options.center_jitter),
                base.1 + rng.gen_range(-options.center_jitter..options.center_jitter),
                rng.gen_range(-options.rotation_jitter..options.rotation_jitter),
            ),
            SampleMode::Grid => {
                let (center_x, center_y) = grid_positions
                    .as_ref()
                    .and_then(|centers| centers.get(index))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "grid sampler could only place {} patches in {} but {} were requested",
                            grid_positions.as_ref().map_or(0, Vec::len),
                            source.path.display(),
                            patch_count
                        )
                    })?;
                (center_x, center_y, 0.0)
            }
            SampleMode::Random => {
                let center = valid_center(image, margin, &mut rng);
                (
                    center.0,
                    center.1,
                    rng.gen_range(options.rotation_min..options.rotation_max),
                )
            }
        };
        let sampled = sample_patch(
            image,
            options,
            center_x,
            center_y,
            rotation_degrees,
            noise.as_ref(),
            &mut rng,
        );
        patches.push(RawPatch {
            index,
            name: format!("patch-{:03}", index + 1),
            identity: source.identity.clone(),
            source_path: source.path.clone(),
            center_x,
            center_y,
            rotation_degrees,
            image: GrayImage::new(
                ImageDimensions {
                    width: options.patch_width,
                    height: options.patch_height,
                },
                sampled,
            )?,
        });
    }
    Ok(patches)
}

fn valid_center(image: &GrayImage, margin: f64, rng: &mut StdRng) -> (f64, f64) {
    (
        rng.gen_range(margin..image.width() as f64 - margin),
        rng.gen_range(margin..image.height() as f64 - margin),
    )
}

impl MosaicOptions {
    fn patch_count(&self, grid_centers: Option<&[(f64, f64)]>) -> usize {
        self.patches.unwrap_or_else(|| {
            if matches!(self.sample_mode, SampleMode::Grid) {
                grid_centers.map_or(0, <[_]>::len)
            } else {
                30
            }
        })
    }

    fn sample_step_x(&self) -> usize {
        self.sample_step_x
            .or(self.sample_step)
            .unwrap_or(self.patch_width)
    }

    fn sample_step_y(&self) -> usize {
        self.sample_step_y
            .or(self.sample_step)
            .unwrap_or(self.patch_height)
    }
}

fn grid_centers(options: &MosaicOptions, image: &GrayImage) -> AppResult<Vec<(f64, f64)>> {
    if image.width() < options.patch_width || image.height() < options.patch_height {
        return Err("source image is smaller than the requested patch size".into());
    }
    let step_x = options.sample_step_x();
    let step_y = options.sample_step_y();
    let half_width = (options.patch_width - 1) as f64 / 2.0;
    let half_height = (options.patch_height - 1) as f64 / 2.0;
    let max_x = image.width() - options.patch_width;
    let max_y = image.height() - options.patch_height;
    let mut centers = Vec::new();
    for origin_y in (0..=max_y).step_by(step_y) {
        for origin_x in (0..=max_x).step_by(step_x) {
            centers.push((origin_x as f64 + half_width, origin_y as f64 + half_height));
            if options.patches.is_some_and(|limit| centers.len() == limit) {
                return Ok(centers);
            }
        }
    }
    Ok(centers)
}

fn sample_patch(
    source: &GrayImage,
    options: &MosaicOptions,
    center_x: f64,
    center_y: f64,
    rotation_degrees: f64,
    noise: Option<&Normal<f64>>,
    rng: &mut StdRng,
) -> Vec<u8> {
    let angle = rotation_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let half_width = (options.patch_width - 1) as f64 / 2.0;
    let half_height = (options.patch_height - 1) as f64 / 2.0;
    let mut pixels = Vec::with_capacity(options.patch_width * options.patch_height);
    for y in 0..options.patch_height {
        let local_y = y as f64 - half_height;
        for x in 0..options.patch_width {
            let local_x = x as f64 - half_width;
            let sample_x = center_x + local_x * cosine - local_y * sine;
            let sample_y = center_y + local_x * sine + local_y * cosine;
            let mut value = sample_bilinear(source, sample_x, sample_y);
            value = 128.0 + (value - 128.0) * options.contrast + options.brightness;
            if let Some(distribution) = noise {
                value += distribution.sample(rng);
            }
            pixels.push(clamp_u8(value));
        }
    }
    pixels
}

fn sample_bilinear(image: &GrayImage, x: f64, y: f64) -> f64 {
    if x < 0.0 || y < 0.0 || x > (image.width() - 1) as f64 || y > (image.height() - 1) as f64 {
        return 128.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let top = f64::from(image.pixels()[y0 * image.width() + x0]) * (1.0 - fx)
        + f64::from(image.pixels()[y0 * image.width() + x1]) * fx;
    let bottom = f64::from(image.pixels()[y1 * image.width() + x0]) * (1.0 - fx)
        + f64::from(image.pixels()[y1 * image.width() + x1]) * fx;
    top * (1.0 - fy) + bottom * fy
}

fn clamp_u8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round_ties_even() as u8
}

fn patch_to_source_transform(patch: &RawPatch, options: &MosaicOptions) -> SimilarityTransform {
    let angle = patch.rotation_degrees.to_radians();
    let half_width = (options.patch_width - 1) as f64 / 2.0;
    let half_height = (options.patch_height - 1) as f64 / 2.0;
    let cosine = angle.cos();
    let sine = angle.sin();
    SimilarityTransform {
        angle,
        tx: patch.center_x - (half_width * cosine - half_height * sine),
        ty: patch.center_y - (half_width * sine + half_height * cosine),
    }
}

fn build_poses(
    patches: &[MosaicPatch],
    edges: &[MosaicEdge],
    ground_truth: &[SimilarityTransform],
    place_components: bool,
) -> Vec<Option<SimilarityTransform>> {
    let node_count = patches.len();
    let mut adjacency = vec![Vec::new(); node_count];
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    for edge in accepted {
        adjacency[edge.a].push((edge.b, edge.transform_ab.inverse()));
        adjacency[edge.b].push((edge.a, edge.transform_ab));
    }
    let components = connected_components(node_count, edges);
    let selected: Vec<_> = if place_components {
        components
            .into_iter()
            .filter(|component| component.len() >= 2)
            .collect()
    } else {
        components.into_iter().take(1).collect()
    };
    let mut poses = vec![None; node_count];
    for component in selected {
        let anchor = *component
            .iter()
            .max_by(|left, right| {
                adjacency[**left]
                    .len()
                    .cmp(&adjacency[**right].len())
                    .then_with(|| patches[**right].raw.name.cmp(&patches[**left].raw.name))
            })
            .unwrap();
        poses[anchor] = Some(ground_truth[anchor]);
        let mut queue = VecDeque::from([anchor]);
        while let Some(current) = queue.pop_front() {
            for (neighbor, transform) in &adjacency[current] {
                if poses[*neighbor].is_none() {
                    poses[*neighbor] = Some(poses[current].unwrap().compose(*transform));
                    queue.push_back(*neighbor);
                }
            }
        }
    }
    poses
}

fn coverage_metrics(
    source: &GrayImage,
    patches: &[MosaicPatch],
    poses: &[Option<SimilarityTransform>],
    ground_truth: &[SimilarityTransform],
    edges: &[MosaicEdge],
    options: &MosaicOptions,
) -> CoverageMetrics {
    const QUALIFIED_FOREGROUND: f64 = 0.10;
    let source_foreground = ridge_foreground_confidence(
        source,
        options.foreground_radius,
        options.foreground_low_stddev,
        options.foreground_high_stddev,
        options.foreground_smooth_radius,
        options.foreground_erosion_radius,
    );
    let truth_poses: Vec<_> = ground_truth.iter().copied().map(Some).collect();
    let sampled_union = foreground_union(source.dimensions(), patches, &truth_poses);
    let placed_union = foreground_union(source.dimensions(), patches, poses);
    let selected_truth: Vec<_> = ground_truth
        .iter()
        .zip(poses)
        .map(|(truth, pose)| pose.map(|_| *truth))
        .collect();
    let selected_truth_union = foreground_union(source.dimensions(), patches, &selected_truth);
    let source_mass = source_foreground.values().iter().sum::<f64>();
    let sampled_mass = sampled_union.iter().sum::<f64>();
    let placed_mass = placed_union.iter().sum::<f64>();
    let source_capture = soft_intersection(source_foreground.values(), &sampled_union);
    let source_placed = soft_intersection(source_foreground.values(), &placed_union);
    let selected_intersection = soft_intersection(&selected_truth_union, &placed_union);
    let selected_union = soft_union(&selected_truth_union, &placed_union);
    let components = connected_components(patches.len(), edges);
    let largest_component_mass = components
        .iter()
        .map(|component| {
            let component_poses: Vec<_> = ground_truth
                .iter()
                .enumerate()
                .map(|(index, truth)| component.contains(&index).then_some(*truth))
                .collect();
            foreground_union(source.dimensions(), patches, &component_poses)
                .iter()
                .sum::<f64>()
        })
        .reduce(f64::max)
        .unwrap_or(0.0);
    let qualified_patches = patches
        .iter()
        .filter(|patch| patch.foreground_coverage >= QUALIFIED_FOREGROUND)
        .count();
    let placed_qualified_patches = patches
        .iter()
        .zip(poses)
        .filter(|(patch, pose)| pose.is_some() && patch.foreground_coverage >= QUALIFIED_FOREGROUND)
        .count();
    CoverageMetrics {
        source_capture_coverage: safe_ratio(source_capture, source_mass),
        source_placed_coverage: safe_ratio(source_placed, source_mass),
        recoverable_coverage: safe_ratio(
            soft_intersection(&sampled_union, &placed_union),
            sampled_mass,
        ),
        reconstruction_iou: safe_ratio(selected_intersection, selected_union),
        placement_precision: safe_ratio(source_placed, placed_mass),
        largest_component_foreground_ratio: safe_ratio(largest_component_mass, sampled_mass),
        qualified_patches,
        placed_qualified_patches,
    }
}

const AUDIT_MIN_TRUTH_OVERLAP: f64 = 0.20;

fn edge_audit_metrics(
    patches: &[MosaicPatch],
    edges: &[MosaicEdge],
    ground_truth: &[SimilarityTransform],
    options: &MosaicOptions,
) -> EdgeAuditMetrics {
    let mut truth_adjacency = vec![Vec::new(); patches.len()];
    let mut correct_adjacency = vec![Vec::new(); patches.len()];
    let mut overlapping_pairs = 0;
    let mut correct_accepted_edges = 0;
    let mut bad_accepted_edges = 0;
    let mut topology_promoted_edges = 0;
    let mut correct_topology_promoted_edges = 0;
    let mut bad_topology_promoted_edges = 0;
    for edge in edges {
        let truth = ground_truth[edge.b].inverse().compose(ground_truth[edge.a]);
        let truth_overlap = patch_overlap_ratio(
            patches[edge.a].raw.image.width(),
            patches[edge.a].raw.image.height(),
            truth,
            2,
        );
        let overlapping = truth_overlap >= AUDIT_MIN_TRUTH_OVERLAP;
        if overlapping {
            overlapping_pairs += 1;
            truth_adjacency[edge.a].push(edge.b);
            truth_adjacency[edge.b].push(edge.a);
        }
        if !edge.accepted {
            continue;
        }
        let topology_promoted = edge.topology_anchor_confirmed;
        if topology_promoted {
            topology_promoted_edges += 1;
        }
        let correct = overlapping
            && transform_angle_error_degrees(edge.transform_ab, truth) <= options.audit_max_angle
            && transform_translation_error(edge.transform_ab, truth)
                <= options.audit_max_translation;
        if correct {
            correct_accepted_edges += 1;
            if topology_promoted {
                correct_topology_promoted_edges += 1;
            }
            correct_adjacency[edge.a].push(edge.b);
            correct_adjacency[edge.b].push(edge.a);
        } else {
            bad_accepted_edges += 1;
            if topology_promoted {
                bad_topology_promoted_edges += 1;
            }
        }
    }
    let ground_truth_largest_component = largest_adjacency_component(&truth_adjacency);
    let correct_largest_component = largest_adjacency_component(&correct_adjacency);
    EdgeAuditMetrics {
        overlapping_pairs,
        correct_accepted_edges,
        bad_accepted_edges,
        topology_promoted_edges,
        correct_topology_promoted_edges,
        bad_topology_promoted_edges,
        topology_promotion_precision: safe_ratio(
            correct_topology_promoted_edges as f64,
            (correct_topology_promoted_edges + bad_topology_promoted_edges) as f64,
        ),
        topology_promotion_recall_gain: safe_ratio(
            correct_topology_promoted_edges as f64,
            overlapping_pairs as f64,
        ),
        edge_precision: safe_ratio(
            correct_accepted_edges as f64,
            (correct_accepted_edges + bad_accepted_edges) as f64,
        ),
        edge_recall: safe_ratio(correct_accepted_edges as f64, overlapping_pairs as f64),
        ground_truth_largest_component,
        correct_largest_component,
        recoverable_component_recall: safe_ratio(
            correct_largest_component as f64,
            ground_truth_largest_component as f64,
        ),
    }
}

fn largest_adjacency_component(adjacency: &[Vec<usize>]) -> usize {
    let mut seen = vec![false; adjacency.len()];
    let mut largest = 0;
    for start in 0..adjacency.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut size = 0;
        let mut queue = VecDeque::from([start]);
        while let Some(current) = queue.pop_front() {
            size += 1;
            for neighbor in &adjacency[current] {
                if !seen[*neighbor] {
                    seen[*neighbor] = true;
                    queue.push_back(*neighbor);
                }
            }
        }
        largest = largest.max(size);
    }
    largest
}

fn graph_signature(patches: &[MosaicPatch], edges: &[MosaicEdge]) -> u64 {
    let mut records = edges
        .iter()
        .filter(|edge| edge.accepted)
        .map(|edge| {
            let left = &patches[edge.a].raw.name;
            let right = &patches[edge.b].raw.name;
            let (first, second, transform) = if left <= right {
                (left, right, edge.transform_ab)
            } else {
                (right, left, edge.transform_ab.inverse())
            };
            (
                first.as_str(),
                second.as_str(),
                (transform.angle * 1_000_000.0).round_ties_even() as i64,
                (transform.tx * 1_000.0).round_ties_even() as i64,
                (transform.ty * 1_000.0).round_ties_even() as i64,
            )
        })
        .collect::<Vec<_>>();
    records.sort_unstable();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    records.hash(&mut hasher);
    hasher.finish()
}

fn foreground_union(
    dimensions: ImageDimensions,
    patches: &[MosaicPatch],
    poses: &[Option<SimilarityTransform>],
) -> Vec<f64> {
    let mut output = vec![0.0_f64; dimensions.pixel_count()];
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for y in 0..patch.foreground.height() {
            for x in 0..patch.foreground.width() {
                let confidence =
                    f64::from(patch.foreground.pixels()[y * patch.foreground.width() + x]) / 255.0;
                if confidence <= 0.0 {
                    continue;
                }
                let (mapped_x, mapped_y) = pose.transform_point(x as f64, y as f64);
                let target_x = mapped_x.round_ties_even() as isize;
                let target_y = mapped_y.round_ties_even() as isize;
                if target_x >= 0
                    && target_y >= 0
                    && target_x < dimensions.width as isize
                    && target_y < dimensions.height as isize
                {
                    let index = target_y as usize * dimensions.width + target_x as usize;
                    output[index] = output[index].max(confidence);
                }
            }
        }
    }
    output
}

fn soft_intersection(first: &[f64], second: &[f64]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(first, second)| first.min(*second))
        .sum()
}

fn soft_union(first: &[f64], second: &[f64]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(first, second)| first.max(*second))
        .sum()
}

fn safe_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator <= f64::EPSILON {
        0.0
    } else {
        numerator / denominator
    }
}

fn write_run_outputs(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
    batch_defaults: bool,
) -> AppResult<()> {
    let patch_dir = output.join("patches");
    let preprocessed_dir = output.join("preprocessed");
    fs::create_dir_all(&patch_dir)?;
    fs::create_dir_all(&preprocessed_dir)?;
    for patch in &result.patches {
        fs::write(
            patch_dir.join(format!("{}.raw", patch.raw.name)),
            patch.raw.image.pixels(),
        )?;
        patch
            .raw
            .image
            .save_pgm(patch_dir.join(format!("{}.pgm", patch.raw.name)))?;
        patch
            .normalized
            .save_pgm(preprocessed_dir.join(format!("{}-normalized.pgm", patch.raw.name)))?;
        patch
            .gabor_visual
            .save_pgm(preprocessed_dir.join(format!("{}-gabor.pgm", patch.raw.name)))?;
        patch
            .foreground
            .save_pgm(preprocessed_dir.join(format!("{}-foreground.pgm", patch.raw.name)))?;
    }
    let descriptor_visuals =
        !options.no_descriptor_visuals && (options.descriptor_visuals || !batch_defaults);
    if descriptor_visuals {
        let descriptor_dir = output.join("descriptors");
        fs::create_dir_all(&descriptor_dir)?;
        for patch in &result.patches {
            write_feature_visualizations(patch, &descriptor_dir, options.descriptor_visual_limit)?;
        }
    }
    write_patch_corpus(output, result)?;
    let ground_truth: Vec<_> = result.ground_truth.iter().copied().map(Some).collect();
    render_mosaic(&result.patches, &ground_truth)?
        .save_pgm(output.join("mosaic-ground-truth.pgm"))?;
    render_mosaic(&result.patches, &result.poses)?.save_pgm(output.join("mosaic-estimated.pgm"))?;
    write_patches_csv(output, result)?;
    write_edges_csv(output, result)?;
    write_topology_promotion_diagnostics_csv(output, result, options)?;
    write_report(output, result, options, descriptor_visuals)?;
    Ok(())
}

fn write_feature_visualizations(
    patch: &MosaicPatch,
    output: &Path,
    maximum_tiles: usize,
) -> AppResult<()> {
    draw_features(&patch.raw.image, &patch.features)
        .save_pgm(output.join(format!("{}-features.pgm", patch.raw.name)))?;
    save_rgb_png(
        &output.join(format!("{}-features.png", patch.raw.name)),
        patch.raw.image.width(),
        patch.raw.image.height(),
        &draw_features_color(&patch.raw.image, &patch.features),
    )?;
    let features = &patch.features[..patch.features.len().min(maximum_tiles)];
    if features.is_empty() {
        return Ok(());
    }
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
        ImageDimensions {
            width: bit_width,
            height: bit_height,
        },
        bit_sheet,
    )?
    .save_pgm(output.join(format!("{}-descriptor-bits.pgm", patch.raw.name)))?;
    save_rgb_png(
        &output.join(format!("{}-descriptor-bits.png", patch.raw.name)),
        bit_width,
        bit_height,
        &bit_sheet_color,
    )?;
    GrayImage::new(
        ImageDimensions {
            width: sheet_width,
            height: sheet_height,
        },
        spectral_sheet,
    )?
    .save_pgm(output.join(format!("{}-spectral.pgm", patch.raw.name)))?;
    save_rgb_png(
        &output.join(format!("{}-spectral.png", patch.raw.name)),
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
        let end_x = (feature.x as f64 + feature.angle.cos() * 5.0).round_ties_even() as isize;
        let end_y = (feature.y as f64 + feature.angle.sin() * 5.0).round_ties_even() as isize;
        let start_x = feature.x as isize;
        let start_y = feature.y as isize;
        let steps = (end_x - start_x).abs().max((end_y - start_y).abs()).max(1);
        for step in 0..=steps {
            let x = (start_x as f64 + (end_x - start_x) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            let y = (start_y as f64 + (end_y - start_y) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            if x >= 0 && y >= 0 && x < image.width() as isize && y < image.height() as isize {
                pixels[y as usize * image.width() + x as usize] = 0;
            }
        }
    }
    GrayImage::new(image.dimensions(), pixels).expect("overlay dimensions remain unchanged")
}

fn draw_features_color(image: &GrayImage, features: &[Feature]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(image.pixels().len() * 3);
    for value in image.pixels() {
        pixels.extend([*value; 3]);
    }
    for feature in features {
        let coherence = feature.coherence.clamp(0.0, 1.0);
        let marker = [
            (255.0 - coherence * 191.0) as u8,
            (64.0 + coherence * 166.0) as u8,
            (64.0 + coherence * 56.0) as u8,
        ];
        for delta_y in -1_isize..=1 {
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                feature.x as isize,
                feature.y as isize + delta_y,
                marker,
            );
        }
        for delta_x in -1_isize..=1 {
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                feature.x as isize + delta_x,
                feature.y as isize,
                marker,
            );
        }
        let end_x = (feature.x as f64 + feature.angle.cos() * 5.0).round_ties_even() as isize;
        let end_y = (feature.y as f64 + feature.angle.sin() * 5.0).round_ties_even() as isize;
        let start_x = feature.x as isize;
        let start_y = feature.y as isize;
        let steps = (end_x - start_x).abs().max((end_y - start_y).abs()).max(1);
        for step in 0..=steps {
            let x = (start_x as f64 + (end_x - start_x) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            let y = (start_y as f64 + (end_y - start_y) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                x,
                y,
                [32, 190, 255],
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

fn write_patch_corpus(output: &Path, result: &SimulationResult) -> AppResult<()> {
    let mut text =
        String::from("index,patch,identity,source_image,center_x,center_y,rotation_deg,raw_path\n");
    for patch in &result.patches {
        text.push_str(&format!(
            "{},{},{},{},{:.17},{:.17},{:.17},{}\n",
            patch.raw.index,
            patch.raw.name,
            csv_escape(&patch.raw.identity),
            csv_escape(&patch.raw.source_path.display().to_string()),
            patch.raw.center_x,
            patch.raw.center_y,
            patch.raw.rotation_degrees,
            csv_escape(&format!("patches/{}.raw", patch.raw.name)),
        ));
    }
    fs::write(output.join("patch-corpus.csv"), text)?;
    Ok(())
}

fn render_mosaic(
    patches: &[MosaicPatch],
    poses: &[Option<SimilarityTransform>],
) -> AppResult<GrayImage> {
    let mut corners = Vec::new();
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for (x, y) in [
            (0.0, 0.0),
            ((patch.raw.image.width() - 1) as f64, 0.0),
            (0.0, (patch.raw.image.height() - 1) as f64),
            (
                (patch.raw.image.width() - 1) as f64,
                (patch.raw.image.height() - 1) as f64,
            ),
        ] {
            corners.push(pose.transform_point(x, y));
        }
    }
    if corners.is_empty() {
        let dimensions = patches.first().map_or(
            ImageDimensions {
                width: 1,
                height: 1,
            },
            |patch| patch.raw.image.dimensions(),
        );
        return Ok(GrayImage::new(
            dimensions,
            vec![128; dimensions.pixel_count()],
        )?);
    }
    let min_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let min_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let max_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let max_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let width = (max_x - min_x + 1.0).max(1.0) as usize;
    let height = (max_y - min_y + 1.0).max(1.0) as usize;
    let mut sums = vec![0.0; width * height];
    let mut weights = vec![0.0; width * height];
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for y in 0..patch.raw.image.height() {
            for x in 0..patch.raw.image.width() {
                let point = pose.transform_point(x as f64, y as f64);
                let local_x = point.0 - min_x;
                let local_y = point.1 - min_y;
                let base_x = local_x.floor() as isize;
                let base_y = local_y.floor() as isize;
                let fraction_x = local_x - base_x as f64;
                let fraction_y = local_y - base_y as f64;
                let value = f64::from(patch.raw.image.pixels()[y * patch.raw.image.width() + x]);
                for (dx, x_weight) in [(0, 1.0 - fraction_x), (1, fraction_x)] {
                    for (dy, y_weight) in [(0, 1.0 - fraction_y), (1, fraction_y)] {
                        let output_x = base_x + dx;
                        let output_y = base_y + dy;
                        if output_x >= 0
                            && output_y >= 0
                            && output_x < width as isize
                            && output_y < height as isize
                        {
                            let index = output_y as usize * width + output_x as usize;
                            let weight = x_weight * y_weight;
                            sums[index] += value * weight;
                            weights[index] += weight;
                        }
                    }
                }
            }
        }
    }
    let pixels = sums
        .iter()
        .zip(weights)
        .map(|(sum, weight)| {
            if weight == 0.0 {
                128
            } else {
                clamp_u8(sum / weight)
            }
        })
        .collect();
    Ok(GrayImage::new(ImageDimensions { width, height }, pixels)?)
}

fn component_map(node_count: usize, edges: &[MosaicEdge]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let components = connected_components(node_count, edges);
    let mut ids = vec![0; node_count];
    for (component_index, component) in components.iter().enumerate() {
        for node in component {
            ids[*node] = component_index + 1;
        }
    }
    (components, ids)
}

fn write_patches_csv(output: &Path, result: &SimulationResult) -> AppResult<()> {
    let (components, ids) = component_map(result.patches.len(), &result.edges);
    let mut text = String::from(
        "patch,component_id,component_size,identity,source_image,center_x,center_y,rotation_deg,foreground_coverage,features,estimated,angle_error_deg,translation_error\n",
    );
    for patch in &result.patches {
        let index = patch.raw.index;
        let pose = result.poses[index];
        let component_id = ids[index];
        text.push_str(&format!(
            "{},{},{},{},{},{:.2},{:.2},{:.2},{:.4},{},{},{},{}\n",
            patch.raw.name,
            component_id,
            components[component_id - 1].len(),
            csv_escape(&patch.raw.identity),
            csv_escape(&patch.raw.source_path.display().to_string()),
            patch.raw.center_x,
            patch.raw.center_y,
            patch.raw.rotation_degrees,
            patch.foreground_coverage,
            patch.features.len(),
            if pose.is_some() { "yes" } else { "no" },
            pose.map(|value| format!(
                "{:.2}",
                transform_angle_error_degrees(value, result.ground_truth[index])
            ))
            .unwrap_or_default(),
            pose.map(|value| format!(
                "{:.2}",
                transform_translation_error(value, result.ground_truth[index])
            ))
            .unwrap_or_default(),
        ));
    }
    fs::write(output.join("patches.csv"), text)?;
    Ok(())
}

fn write_edges_csv(output: &Path, result: &SimulationResult) -> AppResult<()> {
    let (_, ids) = component_map(result.patches.len(), &result.edges);
    let mut edges: Vec<_> = result.edges.iter().collect();
    edges.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut text = String::from(
        "a,b,evidence_kind,descriptor_geometry_accepted,descriptor_corroboration_candidate,component_id,accepted,base_accepted,relaxed_accepted,provisional,cycle_confirmed,expanded,promotion_support,inliers,distinct_hypotheses,second_best_inliers,inlier_margin,hypothesis_score_margin,orientation_rms_deg,pair_distance_rms,avg_hamming,avg_spectral,residual_rms,inlier_spread,estimated_overlap_ratio,overlap_ncc,overlap_corr,overlap_pixels,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty,truth_overlap_ratio,gt_angle_error_deg,gt_translation_error\n",
    );
    for edge in edges {
        let truth = result.ground_truth[edge.b]
            .inverse()
            .compose(result.ground_truth[edge.a]);
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        let truth_overlap = patch_overlap_ratio(
            result.patches[edge.a].raw.image.width(),
            result.patches[edge.a].raw.image.height(),
            truth,
            2,
        );
        text.push_str(&format!(
            "{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.4},{:.2},{:.2},{:.3},{:.4},{:.4},{},{:.3},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},{:.2}\n",
            result.patches[edge.a].raw.name,
            result.patches[edge.b].raw.name,
            edge.evidence_kind,
            yes_no(edge.descriptor_geometry_accepted),
            yes_no(edge.descriptor_corroboration_candidate),
            component,
            yes_no(edge.accepted), yes_no(edge.base_accepted), yes_no(edge.relaxed_accepted),
            yes_no(edge.provisional),
            yes_no(edge.cycle_confirmed), yes_no(edge.expanded), edge.promotion_support, edge.inliers,
            edge.distinct_hypotheses, edge.second_best_inliers, edge.inlier_margin,
            edge.hypothesis_score_margin,
            edge.orientation_rms_degrees, edge.pair_distance_rms,
            edge.average_hamming, edge.average_spectral, edge.residual_rms, edge.inlier_spread,
            edge.overlap_ratio, edge.overlap_ncc, edge.overlap_correlation, edge.overlap_pixels,
            edge.neighbor_consistency, edge.neighbor_hits, edge.neighbor_total,
            edge.geometry_score, edge.score, edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx, edge.transform_ab.ty,
            truth_overlap,
            transform_angle_error_degrees(edge.transform_ab, truth),
            transform_translation_error(edge.transform_ab, truth),
        ));
    }
    fs::write(output.join("pairwise-matches.csv"), text)?;
    Ok(())
}

fn write_topology_promotion_diagnostics_csv(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> AppResult<()> {
    let rows = topology_promotion_diagnostics(result, options, "", "", "", 0);
    let mut text = String::from(
        "a,b,correct,truth_overlap_ratio,gt_angle_error_deg,gt_translation_error,inliers,avg_hamming,avg_spectral,residual_rms,inlier_spread,orientation_rms_deg,pair_distance_rms,estimated_overlap_ratio,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty,topology_support,topology_weighted_support,topology_combined_weighted_support,ending_support,bifurcation_support,gap_support,ordinary_endpoint_support,anchor_descriptor_matches,anchor_descriptor_weighted_support\n",
    );
    for row in rows {
        text.push_str(&format!(
            "{},{},{},{:.4},{:.2},{:.2},{},{:.2},{:.4},{:.2},{:.2},{:.2},{:.2},{:.4},{:.4},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.4},{},{},{},{},{},{:.4}\n",
            row.a,
            row.b,
            yes_no(row.correct),
            row.truth_overlap_ratio,
            row.gt_angle_error_degrees,
            row.gt_translation_error,
            row.inliers,
            row.average_hamming,
            row.average_spectral,
            row.residual_rms,
            row.inlier_spread,
            row.orientation_rms_degrees,
            row.pair_distance_rms,
            row.estimated_overlap_ratio,
            row.neighbor_consistency,
            row.neighbor_hits,
            row.neighbor_total,
            row.geometry_score,
            row.score,
            row.angle_degrees,
            row.tx,
            row.ty,
            row.topology_support,
            row.topology_weighted_support,
            row.topology_combined_weighted_support,
            row.ending_support,
            row.bifurcation_support,
            row.gap_support,
            row.ordinary_endpoint_support,
            row.anchor_descriptor_matches,
            row.anchor_descriptor_weighted_support,
        ));
    }
    fs::write(output.join("topology-promotions.csv"), text)?;
    Ok(())
}

fn topology_promotion_diagnostics(
    result: &SimulationResult,
    options: &MosaicOptions,
    case_name: &str,
    run_id: &str,
    identity: &str,
    seed: u64,
) -> Vec<TopologyPromotionDiagnostic> {
    let anchor_descriptors = topology_anchor_descriptors(&result.patches);
    let anchors_by_patch = topology_anchors_by_patch(result.patches.len(), &anchor_descriptors);
    let mut edges: Vec<_> = result
        .edges
        .iter()
        .filter(|edge| edge.accepted && edge.topology_anchor_confirmed)
        .collect();
    edges.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.a.cmp(&right.a))
            .then_with(|| left.b.cmp(&right.b))
    });
    edges
        .into_iter()
        .map(|edge| {
            let truth = result.ground_truth[edge.b]
                .inverse()
                .compose(result.ground_truth[edge.a]);
            let truth_overlap = patch_overlap_ratio(
                result.patches[edge.a].raw.image.width(),
                result.patches[edge.a].raw.image.height(),
                truth,
                2,
            );
            let angle_error = transform_angle_error_degrees(edge.transform_ab, truth);
            let translation_error = transform_translation_error(edge.transform_ab, truth);
            let correct = truth_overlap >= AUDIT_MIN_TRUTH_OVERLAP
                && angle_error <= options.audit_max_angle
                && translation_error <= options.audit_max_translation;
            let stats = topology_hypothesis_stats(
                &result.patches,
                &anchors_by_patch,
                edge.a,
                edge.b,
                edge.transform_ab,
            );
            TopologyPromotionDiagnostic {
                case_name: case_name.to_owned(),
                run_id: run_id.to_owned(),
                identity: identity.to_owned(),
                seed,
                a: result.patches[edge.a].raw.name.clone(),
                b: result.patches[edge.b].raw.name.clone(),
                correct,
                truth_overlap_ratio: truth_overlap,
                gt_angle_error_degrees: angle_error,
                gt_translation_error: translation_error,
                inliers: edge.inliers,
                average_hamming: edge.average_hamming,
                average_spectral: edge.average_spectral,
                residual_rms: edge.residual_rms,
                inlier_spread: edge.inlier_spread,
                orientation_rms_degrees: edge.orientation_rms_degrees,
                pair_distance_rms: edge.pair_distance_rms,
                estimated_overlap_ratio: edge.overlap_ratio,
                neighbor_consistency: edge.neighbor_consistency,
                neighbor_hits: edge.neighbor_hits,
                neighbor_total: edge.neighbor_total,
                geometry_score: edge.geometry_score,
                score: edge.score,
                angle_degrees: edge.transform_ab.angle.to_degrees(),
                tx: edge.transform_ab.tx,
                ty: edge.transform_ab.ty,
                topology_support: stats.topology_support,
                topology_weighted_support: stats.topology_weighted_support,
                topology_combined_weighted_support: stats.topology_combined_weighted_support,
                ending_support: stats.ending_support,
                bifurcation_support: stats.bifurcation_support,
                gap_support: stats.gap_support,
                ordinary_endpoint_support: stats.ordinary_endpoint_support,
                anchor_descriptor_matches: stats.anchor_descriptor_matches,
                anchor_descriptor_weighted_support: stats.anchor_descriptor_weighted_support,
            }
        })
        .collect()
}

fn write_report(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
    descriptor_visuals: bool,
) -> AppResult<()> {
    let components = connected_components(result.patches.len(), &result.edges);
    let estimated = result.poses.iter().flatten().count();
    let mut report = format!(
        "FT9201 mosaic simulation\n========================\n\npatch_size: {}x{}\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\ncorroboration_candidates: {}\naccepted_edges: {}\ntopology_anchor_confirmed_edges: {}\ncombined_topology_promotion: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\ncomponent_sizes: {}\nsample_mode: {:?}\nmax_features: {}\njobs: {}\nruntime_s: {:.2}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- topology-promotions.csv\n- patches/*.{{raw,pgm}}\n- preprocessed/*-foreground.pgm\n- preprocessed/*-normalized.pgm\n- preprocessed/*-gabor.pgm\n- mosaic-ground-truth.pgm\n- mosaic-estimated.pgm\n",
        options.patch_width,
        options.patch_height,
        result.patches.len(),
        estimated,
        result.edges.len(),
        result
            .edges
            .iter()
            .filter(|edge| edge.base_accepted)
            .count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.descriptor_corroboration_candidate)
            .count(),
        result.edges.iter().filter(|edge| edge.accepted).count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.topology_anchor_confirmed)
            .count(),
        yes_no(options.enable_combined_topology_promotion),
        result.edges.iter().filter(|edge| edge.provisional).count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.cycle_confirmed)
            .count(),
        result.edges.iter().filter(|edge| edge.expanded).count(),
        components.len(),
        components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        components.first().map_or(0, Vec::len),
        components
            .iter()
            .map(Vec::len)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(","),
        options.sample_mode,
        options.max_features,
        options.jobs,
        result.runtime_seconds,
    );
    report.push_str(&format!(
        "\nevidence_mode: {}\ngraph_signature: {:016x}\nrequested_patches: {}\nsample_step_x: {}\nsample_step_y: {}\nforeground_mask: {}\nridge_foreground: {}\nforeground_erosion_radius: {}\nforeground_low_stddev: {:.2}\nforeground_high_stddev: {:.2}\nmin_foreground_support: {:.3}\nmean_foreground_coverage: {:.4}\n",
        if options.image_assisted { "image-assisted-legacy" } else { "descriptor-only" },
        result.graph_signature,
        options
            .patches
            .map(|value| value.to_string())
            .unwrap_or_else(|| "auto".to_owned()),
        options.sample_step_x(),
        options.sample_step_y(),
        yes_no(!options.no_foreground_mask),
        yes_no(!options.no_ridge_foreground),
        options.foreground_erosion_radius,
        options.foreground_low_stddev,
        options.foreground_high_stddev,
        options.min_foreground_support,
        result
            .patches
            .iter()
            .map(|patch| patch.foreground_coverage)
            .sum::<f64>()
            / result.patches.len().max(1) as f64,
    ));
    if !options.image_assisted {
        report.push_str(
            "stitching_evidence: descriptors-and-feature-geometry-only\nsource_image_use: simulation-generation-and-ground-truth-evaluation-only\n",
        );
        report.push_str(&format!(
            "max_orientation_rms_degrees: {:.2}\nmax_pair_distance_rms: {:.2}\ncorroboration_max_orientation_rms_degrees: {:.2}\ncorroboration_max_pair_distance_rms: {:.2}\n",
            options.max_orientation_rms_degrees,
            options.max_pair_distance_rms,
            options.corroboration_max_orientation_rms_degrees,
            options.corroboration_max_pair_distance_rms,
        ));
    }
    report.push_str(&format!(
        "\nedge_audit_metrics:\ntruth_overlap_threshold: {:.4}\noverlapping_pairs: {}\ncorrect_accepted_edges: {}\nbad_accepted_edges: {}\ntopology_promoted_edges: {}\ncorrect_topology_promoted_edges: {}\nbad_topology_promoted_edges: {}\ntopology_promotion_precision: {:.4}\ntopology_promotion_recall_gain: {:.4}\nedge_precision: {:.4}\nedge_recall: {:.4}\nground_truth_largest_component: {}\ncorrect_largest_component: {}\nrecoverable_component_recall: {:.4}\n",
        AUDIT_MIN_TRUTH_OVERLAP,
        result.edge_audit.overlapping_pairs,
        result.edge_audit.correct_accepted_edges,
        result.edge_audit.bad_accepted_edges,
        result.edge_audit.topology_promoted_edges,
        result.edge_audit.correct_topology_promoted_edges,
        result.edge_audit.bad_topology_promoted_edges,
        result.edge_audit.topology_promotion_precision,
        result.edge_audit.topology_promotion_recall_gain,
        result.edge_audit.edge_precision,
        result.edge_audit.edge_recall,
        result.edge_audit.ground_truth_largest_component,
        result.edge_audit.correct_largest_component,
        result.edge_audit.recoverable_component_recall,
    ));
    report.push_str(&format!(
        "\ncoverage_metrics:\nsource_capture_coverage: {:.4}\nsource_placed_coverage: {:.4}\nrecoverable_coverage: {:.4}\nreconstruction_iou: {:.4}\nplacement_precision: {:.4}\nlargest_component_foreground_ratio: {:.4}\nqualified_foreground_threshold: 0.1000\nqualified_patches: {}\nplaced_qualified_patches: {}\nqualified_patch_recall: {:.4}\n",
        result.coverage.source_capture_coverage,
        result.coverage.source_placed_coverage,
        result.coverage.recoverable_coverage,
        result.coverage.reconstruction_iou,
        result.coverage.placement_precision,
        result.coverage.largest_component_foreground_ratio,
        result.coverage.qualified_patches,
        result.coverage.placed_qualified_patches,
        safe_ratio(
            result.coverage.placed_qualified_patches as f64,
            result.coverage.qualified_patches as f64,
        ),
    ));
    if descriptor_visuals {
        report.push_str("- descriptors/*-features.{pgm,png}\n- descriptors/*-descriptor-bits.{pgm,png}\n- descriptors/*-spectral.{pgm,png}\n");
    }
    report.push_str(&program_arguments_report());
    fs::write(output.join("mosaic-report.txt"), report)?;
    Ok(())
}

struct SummaryRow {
    run_id: String,
    identity: String,
    seed: u64,
    output_dir: PathBuf,
    patches: usize,
    pairwise_edges: usize,
    accepted_edges: usize,
    expanded_edges: usize,
    provisional_edges: usize,
    correct_accepted_edges: usize,
    bad_accepted_edges: usize,
    topology_promoted_edges: usize,
    correct_topology_promoted_edges: usize,
    bad_topology_promoted_edges: usize,
    topology_promotion_precision: f64,
    topology_promotion_recall_gain: f64,
    overlapping_pairs: usize,
    edge_precision: f64,
    edge_recall: f64,
    ground_truth_largest_component: usize,
    correct_largest_component: usize,
    recoverable_component_recall: f64,
    graph_signature: u64,
    estimated_patches: usize,
    linked_estimated_patches: usize,
    components: usize,
    nontrivial_components: usize,
    largest_component: usize,
    mean_angle_error: Option<f64>,
    max_angle_error: Option<f64>,
    mean_translation_error: Option<f64>,
    max_translation_error: Option<f64>,
    coverage: CoverageMetrics,
    runtime_seconds: f64,
}

fn summary_row(
    run_id: &str,
    identity: &str,
    seed: u64,
    output: &Path,
    result: &SimulationResult,
    _options: &MosaicOptions,
) -> SummaryRow {
    let components = connected_components(result.patches.len(), &result.edges);
    let (_, component_ids) = component_map(result.patches.len(), &result.edges);
    let linked: Vec<_> = result
        .poses
        .iter()
        .enumerate()
        .filter_map(|(index, pose)| {
            pose.filter(|_| components[component_ids[index] - 1].len() > 1)
                .map(|pose| (index, pose))
        })
        .collect();
    let angle_errors: Vec<_> = linked
        .iter()
        .map(|(index, pose)| transform_angle_error_degrees(*pose, result.ground_truth[*index]))
        .collect();
    let translation_errors: Vec<_> = linked
        .iter()
        .map(|(index, pose)| transform_translation_error(*pose, result.ground_truth[*index]))
        .collect();
    SummaryRow {
        run_id: run_id.to_owned(),
        identity: identity.to_owned(),
        seed,
        output_dir: output.to_path_buf(),
        patches: result.patches.len(),
        pairwise_edges: result.edges.len(),
        accepted_edges: result.edges.iter().filter(|edge| edge.accepted).count(),
        expanded_edges: result.edges.iter().filter(|edge| edge.expanded).count(),
        provisional_edges: result.edges.iter().filter(|edge| edge.provisional).count(),
        correct_accepted_edges: result.edge_audit.correct_accepted_edges,
        bad_accepted_edges: result.edge_audit.bad_accepted_edges,
        topology_promoted_edges: result.edge_audit.topology_promoted_edges,
        correct_topology_promoted_edges: result.edge_audit.correct_topology_promoted_edges,
        bad_topology_promoted_edges: result.edge_audit.bad_topology_promoted_edges,
        topology_promotion_precision: result.edge_audit.topology_promotion_precision,
        topology_promotion_recall_gain: result.edge_audit.topology_promotion_recall_gain,
        overlapping_pairs: result.edge_audit.overlapping_pairs,
        edge_precision: result.edge_audit.edge_precision,
        edge_recall: result.edge_audit.edge_recall,
        ground_truth_largest_component: result.edge_audit.ground_truth_largest_component,
        correct_largest_component: result.edge_audit.correct_largest_component,
        recoverable_component_recall: result.edge_audit.recoverable_component_recall,
        graph_signature: result.graph_signature,
        estimated_patches: result.poses.iter().flatten().count(),
        linked_estimated_patches: linked.len(),
        components: components.len(),
        nontrivial_components: components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        largest_component: components.first().map_or(0, Vec::len),
        mean_angle_error: mean(&angle_errors),
        max_angle_error: maximum(&angle_errors),
        mean_translation_error: mean(&translation_errors),
        max_translation_error: maximum(&translation_errors),
        coverage: result.coverage,
        runtime_seconds: result.runtime_seconds,
    }
}

fn write_batch_outputs(
    output: &Path,
    identities: &[String],
    seeds: &[u64],
    rows: &[SummaryRow],
    options: &MosaicOptions,
) -> AppResult<()> {
    let mut csv = String::from(
        "run_id,identity,seed,output_dir,evidence_mode,graph_signature,patches,pairwise_edges,accepted_edges,expanded_edges,provisional_edges,correct_accepted_edges,bad_accepted_edges,topology_promoted_edges,correct_topology_promoted_edges,bad_topology_promoted_edges,topology_promotion_precision,topology_promotion_recall_gain,overlapping_pairs,edge_precision,edge_recall,ground_truth_largest_component,correct_largest_component,recoverable_component_recall,estimated_patches,linked_estimated_patches,components,nontrivial_components,largest_component,mean_angle_error_deg,max_angle_error_deg,mean_translation_error,max_translation_error,runtime_s,jobs,edge_min_corr,edge_base_min_corr,edge_min_inliers,edge_base_min_inliers,edge_max_hamming,edge_min_spread,source_capture_coverage,source_placed_coverage,recoverable_coverage,reconstruction_iou,placement_precision,largest_component_foreground_ratio,qualified_patches,placed_qualified_patches,qualified_patch_recall\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{:016x},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{},{:.4},{:.4},{},{},{:.4},{},{},{},{},{},{},{},{},{},{:.2},{},{:.3},{:.3},{},{},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.4}\n",
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            csv_escape(&row.output_dir.display().to_string()),
            if options.image_assisted { "image-assisted-legacy" } else { "descriptor-only" },
            row.graph_signature,
            row.patches,
            row.pairwise_edges,
            row.accepted_edges,
            row.expanded_edges,
            row.provisional_edges,
            row.correct_accepted_edges,
            row.bad_accepted_edges,
            row.topology_promoted_edges,
            row.correct_topology_promoted_edges,
            row.bad_topology_promoted_edges,
            row.topology_promotion_precision,
            row.topology_promotion_recall_gain,
            row.overlapping_pairs,
            row.edge_precision,
            row.edge_recall,
            row.ground_truth_largest_component,
            row.correct_largest_component,
            row.recoverable_component_recall,
            row.estimated_patches,
            row.linked_estimated_patches,
            row.components,
            row.nontrivial_components,
            row.largest_component,
            optional_decimal(row.mean_angle_error),
            optional_decimal(row.max_angle_error),
            optional_decimal(row.mean_translation_error),
            optional_decimal(row.max_translation_error),
            row.runtime_seconds,
            options.jobs,
            options.edge_min_corr,
            options.edge_base_min_corr,
            options.edge_min_inliers,
            options.edge_base_min_inliers,
            options.edge_max_hamming,
            options.edge_min_spread,
            row.coverage.source_capture_coverage,
            row.coverage.source_placed_coverage,
            row.coverage.recoverable_coverage,
            row.coverage.reconstruction_iou,
            row.coverage.placement_precision,
            row.coverage.largest_component_foreground_ratio,
            row.coverage.qualified_patches,
            row.coverage.placed_qualified_patches,
            safe_ratio(
                row.coverage.placed_qualified_patches as f64,
                row.coverage.qualified_patches as f64,
            ),
        ));
    }
    fs::write(output.join("mosaic-batch-summary.csv"), csv)?;
    let estimated: Vec<_> = rows.iter().map(|row| row.estimated_patches).collect();
    let largest: Vec<_> = rows.iter().map(|row| row.largest_component).collect();
    let correct_total = rows
        .iter()
        .map(|row| row.correct_accepted_edges)
        .sum::<usize>();
    let bad_total = rows.iter().map(|row| row.bad_accepted_edges).sum::<usize>();
    let topology_promoted_total = rows
        .iter()
        .map(|row| row.topology_promoted_edges)
        .sum::<usize>();
    let correct_topology_promoted_total = rows
        .iter()
        .map(|row| row.correct_topology_promoted_edges)
        .sum::<usize>();
    let bad_topology_promoted_total = rows
        .iter()
        .map(|row| row.bad_topology_promoted_edges)
        .sum::<usize>();
    let overlapping_total = rows.iter().map(|row| row.overlapping_pairs).sum::<usize>();
    let report = format!(
        "FT9201 mosaic batch validation\n==============================\n\nevidence_mode: {}\nruns: {}\nidentities: {}\nseeds: {}\njobs: {}\noverlapping_pairs_total: {}\ncorrect_accepted_edges_total: {}\nbad_accepted_edges_total: {}\ntopology_promoted_edges_total: {}\ncorrect_topology_promoted_edges_total: {}\nbad_topology_promoted_edges_total: {}\ntopology_promotion_precision_aggregate: {:.4}\ntopology_promotion_recall_gain_aggregate: {:.4}\nedge_precision_aggregate: {:.4}\nedge_recall_aggregate: {:.4}\nedge_precision_macro_mean: {:.4}\nedge_recall_macro_mean: {:.4}\nrecoverable_component_recall_mean: {:.4}\nestimated_patches_min/median/max: {}\nlargest_component_min/median/max: {}\nsource_capture_coverage_mean: {:.4}\nsource_placed_coverage_mean: {:.4}\nrecoverable_coverage_mean: {:.4}\nreconstruction_iou_mean: {:.4}\nruntime_s_mean: {:.2}\n{}\noutputs:\n- mosaic-batch-summary.csv\n- <identity>__seed-<seed>/mosaic-report.txt\n- <identity>__seed-<seed>/pairwise-matches.csv\n",
        if options.image_assisted {
            "image-assisted-legacy"
        } else {
            "descriptor-only"
        },
        rows.len(),
        identities.len(),
        seeds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        options.jobs,
        overlapping_total,
        correct_total,
        bad_total,
        topology_promoted_total,
        correct_topology_promoted_total,
        bad_topology_promoted_total,
        safe_ratio(
            correct_topology_promoted_total as f64,
            (correct_topology_promoted_total + bad_topology_promoted_total) as f64,
        ),
        safe_ratio(
            correct_topology_promoted_total as f64,
            overlapping_total as f64
        ),
        safe_ratio(correct_total as f64, (correct_total + bad_total) as f64),
        safe_ratio(correct_total as f64, overlapping_total as f64),
        rows.iter().map(|row| row.edge_precision).sum::<f64>() / rows.len().max(1) as f64,
        rows.iter().map(|row| row.edge_recall).sum::<f64>() / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.recoverable_component_recall)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        min_median_max(&estimated),
        min_median_max(&largest),
        rows.iter()
            .map(|row| row.coverage.source_capture_coverage)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.coverage.source_placed_coverage)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.coverage.recoverable_coverage)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|row| row.coverage.reconstruction_iou)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter().map(|row| row.runtime_seconds).sum::<f64>() / rows.len().max(1) as f64,
        program_arguments_report(),
    );
    fs::write(output.join("mosaic-batch-report.txt"), report)?;
    Ok(())
}

fn write_benchmark_outputs(
    output: &Path,
    suite: MosaicBenchmarkSuite,
    identities: &[String],
    seeds: &[u64],
    cases: &[BenchmarkCase],
    rows: &[(BenchmarkCase, SummaryRow)],
    promotion_diagnostics: &[TopologyPromotionDiagnostic],
    gates: &[BenchmarkGateResult],
    run_artifacts: bool,
    benchmark_jobs: usize,
) -> AppResult<()> {
    write_benchmark_summary_csv(output, rows)?;
    write_benchmark_topology_promotions_csv(output, promotion_diagnostics)?;
    write_benchmark_gates_csv(output, gates)?;
    let correct_total = rows
        .iter()
        .map(|(_, row)| row.correct_accepted_edges)
        .sum::<usize>();
    let bad_total = rows
        .iter()
        .map(|(_, row)| row.bad_accepted_edges)
        .sum::<usize>();
    let topology_promoted_total = rows
        .iter()
        .map(|(_, row)| row.topology_promoted_edges)
        .sum::<usize>();
    let correct_topology_promoted_total = rows
        .iter()
        .map(|(_, row)| row.correct_topology_promoted_edges)
        .sum::<usize>();
    let bad_topology_promoted_total = rows
        .iter()
        .map(|(_, row)| row.bad_topology_promoted_edges)
        .sum::<usize>();
    let overlapping_total = rows
        .iter()
        .map(|(_, row)| row.overlapping_pairs)
        .sum::<usize>();
    let failed_gates = gates.iter().filter(|gate| !gate.passed).count();
    let report = format!(
        "FT9201 deterministic mosaic benchmark\n======================================\n\nsuite: {}\nruns: {}\ncases: {}\nidentities: {}\nseeds: {}\nbenchmark_jobs: {}\nrun_artifacts: {}\ncorrect_accepted_edges_total: {}\nbad_accepted_edges_total: {}\ntopology_promoted_edges_total: {}\ncorrect_topology_promoted_edges_total: {}\nbad_topology_promoted_edges_total: {}\ntopology_promotion_precision_aggregate: {:.4}\ntopology_promotion_recall_gain_aggregate: {:.4}\noverlapping_pairs_total: {}\nedge_precision_aggregate: {:.4}\nedge_recall_aggregate: {:.4}\nrecoverable_component_recall_mean: {:.4}\nreconstruction_iou_mean: {:.4}\nqualified_patch_recall_mean: {:.4}\nfailed_gates: {}\n{}\ncase_definitions:\n{}\noutputs:\n- mosaic-benchmark-summary.csv\n- mosaic-benchmark-topology-promotions.csv\n- mosaic-benchmark-gates.csv\n- mosaic-benchmark-report.txt\n{}\n",
        benchmark_suite_name(suite),
        rows.len(),
        cases.len(),
        identities.join(","),
        seeds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        benchmark_jobs,
        yes_no(run_artifacts),
        correct_total,
        bad_total,
        topology_promoted_total,
        correct_topology_promoted_total,
        bad_topology_promoted_total,
        safe_ratio(
            correct_topology_promoted_total as f64,
            (correct_topology_promoted_total + bad_topology_promoted_total) as f64,
        ),
        safe_ratio(
            correct_topology_promoted_total as f64,
            overlapping_total as f64
        ),
        overlapping_total,
        safe_ratio(correct_total as f64, (correct_total + bad_total) as f64),
        safe_ratio(correct_total as f64, overlapping_total as f64),
        rows.iter()
            .map(|(_, row)| row.recoverable_component_recall)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|(_, row)| row.coverage.reconstruction_iou)
            .sum::<f64>()
            / rows.len().max(1) as f64,
        rows.iter()
            .map(|(_, row)| {
                safe_ratio(
                    row.coverage.placed_qualified_patches as f64,
                    row.coverage.qualified_patches as f64,
                )
            })
            .sum::<f64>()
            / rows.len().max(1) as f64,
        failed_gates,
        program_arguments_report(),
        benchmark_case_report(cases),
        if run_artifacts {
            "- <case>__<identity>__seed-<seed>/mosaic-report.txt\n- <case>__<identity>__seed-<seed>/pairwise-matches.csv\n- <case>__<identity>__seed-<seed>/topology-promotions.csv"
        } else {
            ""
        },
    );
    fs::write(output.join("mosaic-benchmark-report.txt"), report)?;
    Ok(())
}

fn write_benchmark_summary_csv(
    output: &Path,
    rows: &[(BenchmarkCase, SummaryRow)],
) -> AppResult<()> {
    let mut csv = String::from(
        "case,run_id,identity,seed,output_dir,evidence_mode,graph_signature,patches,pairwise_edges,accepted_edges,expanded_edges,provisional_edges,correct_accepted_edges,bad_accepted_edges,topology_promoted_edges,correct_topology_promoted_edges,bad_topology_promoted_edges,topology_promotion_precision,topology_promotion_recall_gain,overlapping_pairs,edge_precision,edge_recall,ground_truth_largest_component,correct_largest_component,recoverable_component_recall,estimated_patches,linked_estimated_patches,components,nontrivial_components,largest_component,mean_angle_error_deg,max_angle_error_deg,mean_translation_error,max_translation_error,runtime_s,source_capture_coverage,source_placed_coverage,recoverable_coverage,reconstruction_iou,placement_precision,largest_component_foreground_ratio,qualified_patches,placed_qualified_patches,qualified_patch_recall\n",
    );
    for (case, row) in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:016x},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{},{:.4},{:.4},{},{},{:.4},{},{},{},{},{},{},{},{},{},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.4}\n",
            csv_escape(&case.name),
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            csv_escape(&row.output_dir.display().to_string()),
            if case.options.image_assisted { "image-assisted-legacy" } else { "descriptor-only" },
            row.graph_signature,
            row.patches,
            row.pairwise_edges,
            row.accepted_edges,
            row.expanded_edges,
            row.provisional_edges,
            row.correct_accepted_edges,
            row.bad_accepted_edges,
            row.topology_promoted_edges,
            row.correct_topology_promoted_edges,
            row.bad_topology_promoted_edges,
            row.topology_promotion_precision,
            row.topology_promotion_recall_gain,
            row.overlapping_pairs,
            row.edge_precision,
            row.edge_recall,
            row.ground_truth_largest_component,
            row.correct_largest_component,
            row.recoverable_component_recall,
            row.estimated_patches,
            row.linked_estimated_patches,
            row.components,
            row.nontrivial_components,
            row.largest_component,
            optional_decimal(row.mean_angle_error),
            optional_decimal(row.max_angle_error),
            optional_decimal(row.mean_translation_error),
            optional_decimal(row.max_translation_error),
            row.runtime_seconds,
            row.coverage.source_capture_coverage,
            row.coverage.source_placed_coverage,
            row.coverage.recoverable_coverage,
            row.coverage.reconstruction_iou,
            row.coverage.placement_precision,
            row.coverage.largest_component_foreground_ratio,
            row.coverage.qualified_patches,
            row.coverage.placed_qualified_patches,
            safe_ratio(
                row.coverage.placed_qualified_patches as f64,
                row.coverage.qualified_patches as f64,
            ),
        ));
    }
    fs::write(output.join("mosaic-benchmark-summary.csv"), csv)?;
    Ok(())
}

fn write_benchmark_topology_promotions_csv(
    output: &Path,
    rows: &[TopologyPromotionDiagnostic],
) -> AppResult<()> {
    let mut csv = String::from(
        "case,run_id,identity,seed,a,b,correct,truth_overlap_ratio,gt_angle_error_deg,gt_translation_error,inliers,avg_hamming,avg_spectral,residual_rms,inlier_spread,orientation_rms_deg,pair_distance_rms,estimated_overlap_ratio,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty,topology_support,topology_weighted_support,topology_combined_weighted_support,ending_support,bifurcation_support,gap_support,ordinary_endpoint_support,anchor_descriptor_matches,anchor_descriptor_weighted_support\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.4},{:.2},{:.2},{},{:.2},{:.4},{:.2},{:.2},{:.2},{:.2},{:.4},{:.4},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.4},{},{},{},{},{},{:.4}\n",
            csv_escape(&row.case_name),
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            row.a,
            row.b,
            yes_no(row.correct),
            row.truth_overlap_ratio,
            row.gt_angle_error_degrees,
            row.gt_translation_error,
            row.inliers,
            row.average_hamming,
            row.average_spectral,
            row.residual_rms,
            row.inlier_spread,
            row.orientation_rms_degrees,
            row.pair_distance_rms,
            row.estimated_overlap_ratio,
            row.neighbor_consistency,
            row.neighbor_hits,
            row.neighbor_total,
            row.geometry_score,
            row.score,
            row.angle_degrees,
            row.tx,
            row.ty,
            row.topology_support,
            row.topology_weighted_support,
            row.topology_combined_weighted_support,
            row.ending_support,
            row.bifurcation_support,
            row.gap_support,
            row.ordinary_endpoint_support,
            row.anchor_descriptor_matches,
            row.anchor_descriptor_weighted_support,
        ));
    }
    fs::write(output.join("mosaic-benchmark-topology-promotions.csv"), csv)?;
    Ok(())
}

fn write_benchmark_gates_csv(output: &Path, gates: &[BenchmarkGateResult]) -> AppResult<()> {
    let mut csv = String::from("gate,value,threshold,passed\n");
    for gate in gates {
        csv.push_str(&format!(
            "{},{:.4},{:.4},{}\n",
            gate.name,
            gate.value,
            gate.threshold,
            yes_no(gate.passed),
        ));
    }
    fs::write(output.join("mosaic-benchmark-gates.csv"), csv)?;
    Ok(())
}

fn benchmark_case_report(cases: &[BenchmarkCase]) -> String {
    cases
        .iter()
        .map(|case| {
            format!(
                "- {}: sample_mode={} descriptor_mode={} patches={} patch_order_seed={}\n",
                case.name,
                sample_mode_name(case.options.sample_mode),
                descriptor_choice_name(case.options.descriptor_mode),
                case.options
                    .patches
                    .map_or_else(String::new, |value| value.to_string()),
                case.options
                    .patch_order_seed
                    .map_or_else(String::new, |value| value.to_string()),
            )
        })
        .collect()
}

fn benchmark_suite_name(value: MosaicBenchmarkSuite) -> &'static str {
    match value {
        MosaicBenchmarkSuite::Configured => "configured",
        MosaicBenchmarkSuite::Core => "core",
        MosaicBenchmarkSuite::DescriptorModes => "descriptor-modes",
    }
}

fn read_benchmark_summary(path: &Path) -> AppResult<Vec<BenchmarkSummaryRecord>> {
    let contents = fs::read_to_string(path)?;
    let mut lines = contents.lines().filter(|line| !line.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| format!("empty benchmark summary: {}", path.display()))?;
    let headers = split_csv_line(header);
    let mut records = Vec::new();
    for (line_index, line) in lines.enumerate() {
        let fields = split_csv_line(line);
        records.push(BenchmarkSummaryRecord {
            case_name: csv_field(path, line_index + 2, &headers, &fields, "case")?.to_owned(),
            identity: csv_field(path, line_index + 2, &headers, &fields, "identity")?.to_owned(),
            seed: csv_field(path, line_index + 2, &headers, &fields, "seed")?.parse()?,
            run_id: csv_field(path, line_index + 2, &headers, &fields, "run_id")?.to_owned(),
            graph_signature: csv_field(path, line_index + 2, &headers, &fields, "graph_signature")?
                .to_owned(),
            bad_accepted_edges: csv_field(
                path,
                line_index + 2,
                &headers,
                &fields,
                "bad_accepted_edges",
            )?
            .parse()?,
            edge_precision: csv_field(path, line_index + 2, &headers, &fields, "edge_precision")?
                .parse()?,
            edge_recall: csv_field(path, line_index + 2, &headers, &fields, "edge_recall")?
                .parse()?,
            recoverable_component_recall: csv_field(
                path,
                line_index + 2,
                &headers,
                &fields,
                "recoverable_component_recall",
            )?
            .parse()?,
            reconstruction_iou: csv_field(
                path,
                line_index + 2,
                &headers,
                &fields,
                "reconstruction_iou",
            )?
            .parse()?,
            qualified_patch_recall: csv_field(
                path,
                line_index + 2,
                &headers,
                &fields,
                "qualified_patch_recall",
            )?
            .parse()?,
        });
    }
    Ok(records)
}

fn csv_field<'a>(
    path: &Path,
    line_number: usize,
    headers: &[String],
    fields: &'a [String],
    name: &str,
) -> AppResult<&'a str> {
    let index = headers
        .iter()
        .position(|header| header == name)
        .ok_or_else(|| format!("{} missing required column {name:?}", path.display()))?;
    fields.get(index).map(String::as_str).ok_or_else(|| {
        format!(
            "{}:{} missing value for required column {name:?}",
            path.display(),
            line_number
        )
        .into()
    })
}

fn split_csv_line(line: &str) -> Vec<String> {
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

fn compare_benchmark_summaries(
    arguments: &MosaicBaselineCompareArgs,
    baseline: &[BenchmarkSummaryRecord],
    current: &[BenchmarkSummaryRecord],
) -> Vec<BenchmarkComparisonRow> {
    let mut baseline_by_key = HashMap::new();
    for record in baseline {
        baseline_by_key.insert(benchmark_record_key(record), record.clone());
    }
    let mut current_by_key = HashMap::new();
    for record in current {
        current_by_key.insert(benchmark_record_key(record), record.clone());
    }
    let mut keys = baseline_by_key.keys().cloned().collect::<Vec<_>>();
    for key in current_by_key.keys() {
        if !baseline_by_key.contains_key(key) {
            keys.push(key.clone());
        }
    }
    keys.sort();
    keys.dedup();
    let baseline_bad_total = baseline
        .iter()
        .map(|record| record.bad_accepted_edges)
        .sum::<isize>();
    let current_bad_total = current
        .iter()
        .map(|record| record.bad_accepted_edges)
        .sum::<isize>();
    let aggregate_bad_delta = current_bad_total - baseline_bad_total;
    keys.into_iter()
        .map(|key| {
            let baseline_record = baseline_by_key.get(&key).cloned();
            let current_record = current_by_key.get(&key).cloned();
            compare_benchmark_record_pair(
                arguments,
                key,
                baseline_record,
                current_record,
                aggregate_bad_delta,
            )
        })
        .collect()
}

fn compare_benchmark_record_pair(
    arguments: &MosaicBaselineCompareArgs,
    key: String,
    baseline: Option<BenchmarkSummaryRecord>,
    current: Option<BenchmarkSummaryRecord>,
    aggregate_bad_delta: isize,
) -> BenchmarkComparisonRow {
    let mut failures = Vec::new();
    let mut status = "matched".to_owned();
    let (
        bad_accepted_edge_delta,
        edge_precision_delta,
        edge_recall_delta,
        recoverable_component_recall_delta,
        reconstruction_iou_delta,
        qualified_patch_recall_delta,
        graph_signature_changed,
    ) = if let (Some(baseline), Some(current)) = (&baseline, &current) {
        let graph_signature_changed = baseline.graph_signature != current.graph_signature;
        if aggregate_bad_delta > arguments.max_bad_accepted_edge_increase {
            failures.push(format!(
                "aggregate bad accepted edge increase {aggregate_bad_delta} exceeds allowed {}",
                arguments.max_bad_accepted_edge_increase
            ));
        }
        let bad_delta = current.bad_accepted_edges - baseline.bad_accepted_edges;
        if bad_delta > arguments.max_bad_accepted_edge_increase {
            failures.push(format!(
                "bad accepted edges increased by {bad_delta}, allowed {}",
                arguments.max_bad_accepted_edge_increase
            ));
        }
        let precision_delta = current.edge_precision - baseline.edge_precision;
        check_metric_drop(
            &mut failures,
            "edge_precision",
            precision_delta,
            arguments.max_edge_precision_drop,
        );
        let recall_delta = current.edge_recall - baseline.edge_recall;
        check_metric_drop(
            &mut failures,
            "edge_recall",
            recall_delta,
            arguments.max_edge_recall_drop,
        );
        let recoverable_delta =
            current.recoverable_component_recall - baseline.recoverable_component_recall;
        check_metric_drop(
            &mut failures,
            "recoverable_component_recall",
            recoverable_delta,
            arguments.max_recoverable_component_recall_drop,
        );
        let iou_delta = current.reconstruction_iou - baseline.reconstruction_iou;
        check_metric_drop(
            &mut failures,
            "reconstruction_iou",
            iou_delta,
            arguments.max_reconstruction_iou_drop,
        );
        let qualified_delta = current.qualified_patch_recall - baseline.qualified_patch_recall;
        check_metric_drop(
            &mut failures,
            "qualified_patch_recall",
            qualified_delta,
            arguments.max_qualified_patch_recall_drop,
        );
        if arguments.fail_on_graph_signature_change && graph_signature_changed {
            failures.push("graph signature changed".to_owned());
        }
        (
            Some(bad_delta),
            Some(precision_delta),
            Some(recall_delta),
            Some(recoverable_delta),
            Some(iou_delta),
            Some(qualified_delta),
            graph_signature_changed,
        )
    } else {
        match (&baseline, &current) {
            (Some(_), None) => {
                status = "missing-current".to_owned();
                if !arguments.allow_missing_runs {
                    failures.push("baseline run missing from current summary".to_owned());
                }
            }
            (None, Some(_)) => {
                status = "new-current".to_owned();
                if !arguments.allow_new_runs {
                    failures.push("current run missing from baseline summary".to_owned());
                }
            }
            (None, None) => unreachable!("comparison key must have at least one side"),
            (Some(_), Some(_)) => unreachable!("matched case handled above"),
        }
        (None, None, None, None, None, None, false)
    };
    BenchmarkComparisonRow {
        key,
        status,
        baseline,
        current,
        bad_accepted_edge_delta,
        edge_precision_delta,
        edge_recall_delta,
        recoverable_component_recall_delta,
        reconstruction_iou_delta,
        qualified_patch_recall_delta,
        graph_signature_changed,
        failures,
    }
}

fn check_metric_drop(failures: &mut Vec<String>, name: &str, delta: f64, allowed_drop: f64) {
    if delta < -allowed_drop {
        failures.push(format!(
            "{name} dropped by {:.4}, allowed {:.4}",
            -delta, allowed_drop
        ));
    }
}

fn benchmark_record_key(record: &BenchmarkSummaryRecord) -> String {
    format!("{}|{}|{}", record.case_name, record.identity, record.seed)
}

fn write_baseline_compare_outputs(
    output: &Path,
    arguments: &MosaicBaselineCompareArgs,
    rows: &[BenchmarkComparisonRow],
) -> AppResult<()> {
    write_baseline_compare_csv(output, rows)?;
    write_baseline_compare_report(output, arguments, rows)?;
    Ok(())
}

fn write_baseline_compare_csv(output: &Path, rows: &[BenchmarkComparisonRow]) -> AppResult<()> {
    let mut csv = String::from(
        "key,status,baseline_run_id,current_run_id,baseline_graph_signature,current_graph_signature,graph_signature_changed,baseline_bad_accepted_edges,current_bad_accepted_edges,bad_accepted_edge_delta,edge_precision_delta,edge_recall_delta,recoverable_component_recall_delta,reconstruction_iou_delta,qualified_patch_recall_delta,passed,failures\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_escape(&row.key),
            csv_escape(&row.status),
            csv_escape(&optional_record_text(&row.baseline, |record| &record.run_id)),
            csv_escape(&optional_record_text(&row.current, |record| &record.run_id)),
            csv_escape(&optional_record_text(&row.baseline, |record| {
                &record.graph_signature
            })),
            csv_escape(&optional_record_text(&row.current, |record| {
                &record.graph_signature
            })),
            yes_no(row.graph_signature_changed),
            row.baseline
                .as_ref()
                .map_or_else(String::new, |record| record.bad_accepted_edges.to_string()),
            row.current
                .as_ref()
                .map_or_else(String::new, |record| record.bad_accepted_edges.to_string()),
            optional_signed_integer(row.bad_accepted_edge_delta),
            optional_delta(row.edge_precision_delta),
            optional_delta(row.edge_recall_delta),
            optional_delta(row.recoverable_component_recall_delta),
            optional_delta(row.reconstruction_iou_delta),
            optional_delta(row.qualified_patch_recall_delta),
            yes_no(row.failures.is_empty()),
            csv_escape(&row.failures.join("; ")),
        ));
    }
    fs::write(output.join("mosaic-baseline-comparison.csv"), csv)?;
    Ok(())
}

fn write_baseline_compare_report(
    output: &Path,
    arguments: &MosaicBaselineCompareArgs,
    rows: &[BenchmarkComparisonRow],
) -> AppResult<()> {
    let failures = rows.iter().filter(|row| !row.failures.is_empty()).count();
    let matched = rows.iter().filter(|row| row.status == "matched").count();
    let missing = rows
        .iter()
        .filter(|row| row.status == "missing-current")
        .count();
    let new = rows
        .iter()
        .filter(|row| row.status == "new-current")
        .count();
    let graph_changed = rows
        .iter()
        .filter(|row| row.graph_signature_changed)
        .count();
    let mut report = format!(
        "Mosaic benchmark baseline comparison\n====================================\n\nbaseline: {}\ncurrent: {}\nrows: {}\nmatched: {}\nmissing_current: {}\nnew_current: {}\ngraph_signature_changed: {}\nfailed_rows: {}\n\nthresholds:\n- max_bad_accepted_edge_increase: {}\n- max_edge_precision_drop: {:.4}\n- max_edge_recall_drop: {:.4}\n- max_recoverable_component_recall_drop: {:.4}\n- max_reconstruction_iou_drop: {:.4}\n- max_qualified_patch_recall_drop: {:.4}\n- fail_on_graph_signature_change: {}\n- allow_missing_runs: {}\n- allow_new_runs: {}\n{}\noutputs:\n- mosaic-baseline-comparison.csv\n- mosaic-baseline-comparison-report.txt\n",
        arguments.baseline.display(),
        arguments.current.display(),
        rows.len(),
        matched,
        missing,
        new,
        graph_changed,
        failures,
        arguments.max_bad_accepted_edge_increase,
        arguments.max_edge_precision_drop,
        arguments.max_edge_recall_drop,
        arguments.max_recoverable_component_recall_drop,
        arguments.max_reconstruction_iou_drop,
        arguments.max_qualified_patch_recall_drop,
        yes_no(arguments.fail_on_graph_signature_change),
        yes_no(arguments.allow_missing_runs),
        yes_no(arguments.allow_new_runs),
        program_arguments_report(),
    );
    if failures > 0 {
        report.push_str("\nfailed_rows:\n");
        for row in rows.iter().filter(|row| !row.failures.is_empty()) {
            report.push_str(&format!("- {}: {}\n", row.key, row.failures.join("; ")));
        }
    }
    fs::write(output.join("mosaic-baseline-comparison-report.txt"), report)?;
    Ok(())
}

fn optional_record_text<T>(record: &Option<BenchmarkSummaryRecord>, value: T) -> String
where
    T: Fn(&BenchmarkSummaryRecord) -> &str,
{
    record
        .as_ref()
        .map_or_else(String::new, |record| value(record).to_owned())
}

fn optional_signed_integer(value: Option<isize>) -> String {
    value.map_or_else(String::new, |value| value.to_string())
}

fn optional_delta(value: Option<f64>) -> String {
    value.map_or_else(String::new, |value| format!("{value:.4}"))
}

fn min_median_max(values: &[usize]) -> String {
    if values.is_empty() {
        return "0/0/0".to_owned();
    }
    let mut ordered = values.to_vec();
    ordered.sort_unstable();
    format!(
        "{}/{}/{}",
        ordered[0],
        ordered[ordered.len() / 2],
        ordered[ordered.len() - 1]
    )
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn maximum(values: &[f64]) -> Option<f64> {
    values.iter().copied().reduce(f64::max)
}

fn optional_decimal(value: Option<f64>) -> String {
    value.map(|value| format!("{value:.2}")).unwrap_or_default()
}

fn parse_seeds(value: &str) -> AppResult<Vec<u64>> {
    value
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| Ok(part.trim().parse()?))
        .collect()
}

fn safe_name(value: &str) -> String {
    let value: String = value
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    value.trim_matches('_').to_owned()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fvc_and_subject_finger_identities() {
        assert_eq!(
            identity_from_path("FVC2002_DB3_B", Path::new("101_2.tif")),
            "FVC2002_DB3_B:101"
        );
        assert_eq!(
            identity_from_path("dataset", Path::new("subject_thumb_3.png")),
            "dataset:subject_thumb"
        );
    }

    #[test]
    fn parses_seed_lists_and_safe_names() {
        assert_eq!(parse_seeds("1, 2,3").unwrap(), [1, 2, 3]);
        assert_eq!(safe_name("FVC2002_DB3_B:101"), "FVC2002_DB3_B_101");
    }

    #[test]
    fn shell_quotes_arguments_for_reproducible_reports() {
        assert_eq!(shell_quote("--jobs"), "--jobs");
        assert_eq!(shell_quote("two words"), "'two words'");
        assert_eq!(shell_quote("it's"), "'it'\"'\"'s'");
    }

    #[test]
    fn grid_centers_walk_left_to_right_then_next_row() {
        let options = MosaicOptions {
            patches: Some(4),
            sample_mode: SampleMode::Grid,
            sample_step: Some(2),
            patch_width: 3,
            patch_height: 3,
            ..default_options()
        };
        let image = GrayImage::new(
            ImageDimensions {
                width: 7,
                height: 7,
            },
            vec![0; 49],
        )
        .unwrap();

        let centers = grid_centers(&options, &image).unwrap();

        assert_eq!(
            centers,
            vec![(1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (1.0, 3.0)]
        );
    }

    #[test]
    fn grid_mode_defaults_step_to_patch_width() {
        let options = MosaicOptions {
            patches: None,
            sample_step: None,
            patch_width: 64,
            ..default_options()
        };
        assert_eq!(options.sample_step_x(), 64);
        assert_eq!(options.sample_step_y(), 80);
    }

    #[test]
    fn grid_mode_honors_axis_specific_steps_and_unbounded_patch_count() {
        let options = MosaicOptions {
            patches: None,
            sample_mode: SampleMode::Grid,
            sample_step_x: Some(3),
            sample_step_y: Some(2),
            patch_width: 3,
            patch_height: 3,
            ..default_options()
        };
        let image = GrayImage::new(
            ImageDimensions {
                width: 7,
                height: 7,
            },
            vec![0; 49],
        )
        .unwrap();

        let centers = grid_centers(&options, &image).unwrap();

        assert_eq!(
            centers,
            vec![
                (1.0, 1.0),
                (4.0, 1.0),
                (1.0, 3.0),
                (4.0, 3.0),
                (1.0, 5.0),
                (4.0, 5.0),
            ]
        );
        assert_eq!(options.patch_count(Some(&centers)), 6);
    }

    fn default_options() -> MosaicOptions {
        MosaicOptions {
            inputs: Vec::new(),
            patches: Some(30),
            sample_mode: SampleMode::Random,
            sample_step: None,
            sample_step_x: None,
            sample_step_y: None,
            center_jitter: 24.0,
            rotation_jitter: 25.0,
            rotation_min: -180.0,
            rotation_max: 180.0,
            contrast: 1.0,
            brightness: 0.0,
            noise: 0.0,
            patch_width: 64,
            patch_height: 80,
            max_features: 64,
            nonmax_radius: 2,
            descriptor_mode: DescriptorChoice::Random,
            image_assisted: false,
            enable_combined_topology_promotion: false,
            patch_order_seed: None,
            min_response_pct: 75.0,
            min_coherence: 0.18,
            border: 10,
            no_foreground_mask: false,
            no_ridge_foreground: false,
            foreground_radius: 7,
            foreground_low_stddev: 5.0,
            foreground_high_stddev: 12.0,
            foreground_smooth_radius: 2,
            foreground_erosion_radius: 2,
            min_foreground_center: 0.15,
            min_foreground_support: 0.25,
            max_distance: 84,
            ratio: 0.85,
            mutual: true,
            ransac_error: 8.0,
            max_orientation_rms_degrees: 3.0,
            max_pair_distance_rms: 1.25,
            corroboration_max_orientation_rms_degrees: 4.0,
            corroboration_max_pair_distance_rms: 1.4,
            spectral_weight: 20.0,
            spectral_max_distance: 0.8,
            edge_min_inliers: 2,
            edge_base_min_inliers: 3,
            edge_max_hamming: 40.0,
            edge_max_residual: 4.5,
            edge_min_spread: 8.0,
            edge_min_geometry: 40.0,
            edge_min_neighbor: 0.25,
            edge_base_min_corr: 0.75,
            edge_min_corr: 0.6,
            edge_cycle_confirm: true,
            edge_cycle_min_inliers: 2,
            edge_cycle_min_geometry: 0.0,
            edge_cycle_min_neighbor: 0.0,
            edge_cycle_angle_error: 8.0,
            edge_cycle_translation_error: 12.0,
            no_promote_provisional: false,
            expand_min_inliers: 2,
            promote_min_inliers: 2,
            promote_min_corr: 0.6,
            promote_min_spread: 8.0,
            promote_min_geometry: 40.0,
            promote_min_neighbor: 0.25,
            promote_angle_error: 6.0,
            promote_translation_error: 8.0,
            expand_components: false,
            no_expand_components: false,
            expand_min_support: 2,
            expand_min_corr: 0.6,
            expand_strong_inliers: 3,
            expand_min_strong_support: 1,
            expand_min_spread: 8.0,
            expand_max_hamming: 64.0,
            expand_max_spectral: 9_999.0,
            expand_min_geometry: 40.0,
            expand_min_neighbor: 0.25,
            expand_max_residual: 4.5,
            expand_angle_error: 8.0,
            expand_translation_error: 12.0,
            expand_spectral_weight: 20.0,
            ncc_step: 2,
            ncc_min_pixels: 20,
            ncc_weight: 50.0,
            jobs: 1,
            chunksize: 1,
            audit_max_angle: 5.0,
            audit_max_translation: 8.0,
            no_place_components: false,
            no_descriptor_visuals: false,
            descriptor_visuals: false,
            descriptor_visual_limit: 32,
        }
    }

    #[test]
    fn foreground_union_uses_patch_pose_and_maximum_confidence() {
        let dimensions = ImageDimensions {
            width: 2,
            height: 2,
        };
        let raw_image = GrayImage::new(dimensions, vec![128; 4]).unwrap();
        let foreground = GrayImage::new(dimensions, vec![255, 0, 0, 128]).unwrap();
        let patch = MosaicPatch {
            raw: RawPatch {
                index: 0,
                name: "patch-001".to_owned(),
                identity: "test:1".to_owned(),
                source_path: PathBuf::from("test.pgm"),
                center_x: 0.0,
                center_y: 0.0,
                rotation_degrees: 0.0,
                image: raw_image.clone(),
            },
            foreground,
            foreground_coverage: 0.375,
            normalized: raw_image.clone(),
            enhanced: raw_image.clone(),
            gabor_visual: raw_image.clone(),
            topology_binary: raw_image.clone(),
            topology_endpoints: Vec::new(),
            topology: Vec::new(),
            topology_orientation: vec![0.0; 4],
            topology_coherence: vec![0.0; 4],
            features: Vec::new(),
        };
        let union = foreground_union(
            ImageDimensions {
                width: 4,
                height: 4,
            },
            &[patch],
            &[Some(SimilarityTransform {
                angle: 0.0,
                tx: 1.0,
                ty: 1.0,
            })],
        );

        assert!((union[5] - 1.0).abs() < f64::EPSILON);
        assert!((union[10] - 128.0 / 255.0).abs() < f64::EPSILON);
        assert_eq!(union.iter().filter(|value| **value > 0.0).count(), 2);
    }

    #[test]
    fn soft_coverage_helpers_handle_empty_and_overlapping_fields() {
        let first = [0.0, 0.5, 1.0];
        let second = [0.0, 1.0, 0.5];
        assert!((soft_intersection(&first, &second) - 1.0).abs() < f64::EPSILON);
        assert!((soft_union(&first, &second) - 2.0).abs() < f64::EPSILON);
        assert!(safe_ratio(1.0, 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn largest_adjacency_component_counts_isolated_nodes() {
        let adjacency = vec![vec![1], vec![0, 2], vec![1], Vec::new()];
        assert_eq!(largest_adjacency_component(&adjacency), 3);
        assert_eq!(largest_adjacency_component(&[Vec::new(), Vec::new()]), 1);
        assert_eq!(largest_adjacency_component(&[]), 0);
    }
}
