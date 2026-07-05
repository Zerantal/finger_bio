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
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, ValueEnum};
use finger_bio_core::{
    DescriptorEvidence, DescriptorMode, EdgeAcceptanceConfig, EdgeMeasurementConfig, Feature,
    FeatureConfig, ForegroundConfig, GrayImage, ImageDimensions, MatchConfig, MosaicEdge,
    PatchEvidence, RidgeTopologyEndpoint, RidgeTopologyEvent, SimilarityTransform,
    TopologyPatchEvidence, TopologyPromotionConfig, apply_combined_topology_promotion,
    apply_edge_acceptance, connected_components, extract_features, measure_descriptor_edge,
    measure_mosaic_edge, patch_overlap_ratio, ridge_foreground_confidence,
    topology_anchor_descriptors, topology_anchors_by_patch, topology_hypothesis_stats,
    transform_angle_error_degrees, transform_translation_error,
};
use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

mod output;
mod sampling;
mod sources;

use output::*;
use sampling::*;
use sources::*;

type AppError = Box<dyn Error + Send + Sync>;
type AppResult<T> = Result<T, AppError>;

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

fn mosaic_topology_evidence(patches: &[MosaicPatch]) -> Vec<TopologyPatchEvidence<'_>> {
    patches
        .iter()
        .enumerate()
        .map(|(index, patch)| TopologyPatchEvidence {
            index,
            dimensions: patch.raw.image.dimensions(),
            features: &patch.features,
            topology_binary: &patch.topology_binary,
            topology_events: &patch.topology,
            topology_endpoints: &patch.topology_endpoints,
            topology_orientation: &patch.topology_orientation,
            topology_coherence: &patch.topology_coherence,
        })
        .collect()
}

fn mosaic_topology_promotion_config() -> TopologyPromotionConfig {
    TopologyPromotionConfig::default()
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
        let evidence = mosaic_topology_evidence(&patches);
        apply_combined_topology_promotion(
            &evidence,
            &mut edges,
            measurement,
            mosaic_topology_promotion_config(),
        );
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
    let evidence = mosaic_topology_evidence(&result.patches);
    let config = mosaic_topology_promotion_config();
    let anchor_descriptors = topology_anchor_descriptors(&evidence, config);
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
                &evidence,
                &anchors_by_patch,
                edge.a,
                edge.b,
                edge.transform_ab,
                config,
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
