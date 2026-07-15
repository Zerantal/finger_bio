use std::path::PathBuf;

use clap::{Args, ValueEnum};
use finger_bio_core::{
    Feature, GrayImage, MosaicEdge, RidgeMap, RidgeMapTopologyDiagnostic, RidgeTopologyEndpoint,
    RidgeTopologyEvent, SimilarityTransform, SoftTopologyEvent, TopologyJunctionRejection,
};

pub(super) use crate::common::{
    DescriptorChoice, TopologyThinningChoice, descriptor_choice_name, topology_thinning_choice_name,
};

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(super) enum SampleMode {
    Clustered,
    Grid,
    #[default]
    Random,
}

pub(super) fn sample_mode_name(value: SampleMode) -> &'static str {
    match value {
        SampleMode::Clustered => "clustered",
        SampleMode::Grid => "grid",
        SampleMode::Random => "random",
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(super) enum MosaicBenchmarkSuite {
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
    pub(super) inputs: Vec<PathBuf>,
    #[arg(long)]
    pub(super) patches: Option<usize>,
    #[arg(long, value_enum, default_value_t = SampleMode::Random)]
    pub(super) sample_mode: SampleMode,
    /// Shared step size fallback for `grid` sampling.
    #[arg(long)]
    pub(super) sample_step: Option<usize>,
    /// Horizontal step size in pixels for `grid` sampling.
    #[arg(long)]
    pub(super) sample_step_x: Option<usize>,
    /// Vertical step size in pixels for `grid` sampling.
    #[arg(long)]
    pub(super) sample_step_y: Option<usize>,
    #[arg(long, default_value_t = 24.0)]
    pub(super) center_jitter: f64,
    #[arg(long, default_value_t = 25.0)]
    pub(super) rotation_jitter: f64,
    #[arg(long, default_value_t = -180.0, allow_hyphen_values = true)]
    pub(super) rotation_min: f64,
    #[arg(long, default_value_t = 180.0, allow_hyphen_values = true)]
    pub(super) rotation_max: f64,
    #[arg(long, default_value_t = 1.0)]
    pub(super) contrast: f64,
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub(super) brightness: f64,
    #[arg(long, default_value_t = 0.0)]
    pub(super) noise: f64,
    #[arg(long, default_value_t = 64)]
    pub(super) patch_width: usize,
    #[arg(long, default_value_t = 80)]
    pub(super) patch_height: usize,
    #[arg(long, default_value_t = 64)]
    pub(super) max_features: usize,
    #[arg(long, default_value_t = 2)]
    pub(super) nonmax_radius: usize,
    #[arg(long, value_enum, default_value_t = DescriptorChoice::Random)]
    pub(super) descriptor_mode: DescriptorChoice,
    /// Legacy mode: allow enhanced frame pixels to validate descriptor matches.
    #[arg(long)]
    pub(super) image_assisted: bool,
    /// Experimental: allow combined hard-topology plus anchored ridge-flow
    /// support to promote otherwise rejected descriptor-only edges.
    #[arg(long)]
    pub(super) enable_combined_topology_promotion: bool,
    /// Experimental: allow anchor-relative contact-blob constellations to
    /// promote near-miss descriptor geometry edges.
    #[arg(long)]
    pub(super) enable_contact_blob_promotion: bool,
    /// Experimental: promote safe descriptor near-misses in the hand-tuned
    /// probability band [0.45, 0.60].
    #[arg(long)]
    pub(super) enable_probabilistic_promotion: bool,
    /// Compatibility alias: RidgeMap topology is now the default.
    #[arg(long)]
    pub(super) use_ridgemap_topology: bool,
    /// Use the legacy hard topology extractor instead of RidgeMap topology.
    #[arg(long)]
    pub(super) use_legacy_topology: bool,
    #[arg(long, value_enum, default_value_t = TopologyThinningChoice::ZhangSuen)]
    pub(super) topology_thinning: TopologyThinningChoice,
    #[arg(long, default_value_t = 1)]
    pub(super) topology_thinning_scale: usize,
    /// Deterministically permute sampled patches before stitching.
    #[arg(long)]
    pub(super) patch_order_seed: Option<u64>,
    #[arg(long, default_value_t = 75.0)]
    pub(super) min_response_pct: f64,
    #[arg(long, default_value_t = 0.18)]
    pub(super) min_coherence: f64,
    #[arg(long, default_value_t = 10)]
    pub(super) border: usize,
    #[arg(long)]
    pub(super) no_foreground_mask: bool,
    /// Use only local contrast for foreground segmentation.
    #[arg(long)]
    pub(super) no_ridge_foreground: bool,
    #[arg(long, default_value_t = 7)]
    pub(super) foreground_radius: usize,
    #[arg(long, default_value_t = 3.0)]
    pub(super) foreground_low_stddev: f64,
    #[arg(long, default_value_t = 12.0)]
    pub(super) foreground_high_stddev: f64,
    #[arg(long, default_value_t = 2)]
    pub(super) foreground_smooth_radius: usize,
    #[arg(long, default_value_t = 2)]
    pub(super) foreground_erosion_radius: usize,
    #[arg(long, default_value_t = 0.15)]
    pub(super) min_foreground_center: f64,
    #[arg(long, default_value_t = 0.25)]
    pub(super) min_foreground_support: f64,
    #[arg(long, default_value_t = 84)]
    pub(super) max_distance: usize,
    #[arg(long, default_value_t = 0.85)]
    pub(super) ratio: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(super) mutual: bool,
    #[arg(long, default_value_t = 8.0)]
    pub(super) ransac_error: f64,
    #[arg(long, default_value_t = 3.0)]
    pub(super) max_orientation_rms_degrees: f64,
    #[arg(long, default_value_t = 1.25)]
    pub(super) max_pair_distance_rms: f64,
    #[arg(long, default_value_t = 4.0)]
    pub(super) corroboration_max_orientation_rms_degrees: f64,
    #[arg(long, default_value_t = 1.4)]
    pub(super) corroboration_max_pair_distance_rms: f64,
    #[arg(long, default_value_t = 20.0)]
    pub(super) spectral_weight: f64,
    #[arg(long, default_value_t = 0.8)]
    pub(super) spectral_max_distance: f64,
    #[arg(long, default_value_t = 2)]
    pub(super) edge_min_inliers: usize,
    #[arg(long, default_value_t = 3)]
    pub(super) edge_base_min_inliers: usize,
    #[arg(long, default_value_t = 40.0)]
    pub(super) edge_max_hamming: f64,
    #[arg(long, default_value_t = 4.5)]
    pub(super) edge_max_residual: f64,
    #[arg(long, default_value_t = 8.0)]
    pub(super) edge_min_spread: f64,
    #[arg(long, default_value_t = 40.0)]
    pub(super) edge_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    pub(super) edge_min_neighbor: f64,
    #[arg(long, default_value_t = 0.60)]
    pub(super) edge_min_corr: f64,
    #[arg(long, default_value_t = 0.75)]
    pub(super) edge_base_min_corr: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(super) edge_cycle_confirm: bool,
    #[arg(long, default_value_t = 2)]
    pub(super) edge_cycle_min_inliers: usize,
    #[arg(long, default_value_t = 0.0)]
    pub(super) edge_cycle_min_geometry: f64,
    #[arg(long, default_value_t = 0.0)]
    pub(super) edge_cycle_min_neighbor: f64,
    #[arg(long, default_value_t = 8.0)]
    pub(super) edge_cycle_angle_error: f64,
    #[arg(long, default_value_t = 12.0)]
    pub(super) edge_cycle_translation_error: f64,
    #[arg(long)]
    pub(super) no_promote_provisional: bool,
    #[arg(long, default_value_t = 2)]
    pub(super) promote_min_inliers: usize,
    #[arg(long, default_value_t = 0.60)]
    pub(super) promote_min_corr: f64,
    #[arg(long, default_value_t = 8.0)]
    pub(super) promote_min_spread: f64,
    #[arg(long, default_value_t = 40.0)]
    pub(super) promote_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    pub(super) promote_min_neighbor: f64,
    #[arg(long, default_value_t = 6.0)]
    pub(super) promote_angle_error: f64,
    #[arg(long, default_value_t = 8.0)]
    pub(super) promote_translation_error: f64,
    #[arg(long)]
    pub(super) expand_components: bool,
    #[arg(long)]
    pub(super) no_expand_components: bool,
    #[arg(long, default_value_t = 2)]
    pub(super) expand_min_support: usize,
    #[arg(long, default_value_t = 2)]
    pub(super) expand_min_inliers: usize,
    #[arg(long, default_value_t = 3)]
    pub(super) expand_strong_inliers: usize,
    #[arg(long, default_value_t = 1)]
    pub(super) expand_min_strong_support: usize,
    #[arg(long, default_value_t = 8.0)]
    pub(super) expand_min_spread: f64,
    #[arg(long, default_value_t = 64.0)]
    pub(super) expand_max_hamming: f64,
    #[arg(long, default_value_t = 9_999.0)]
    pub(super) expand_max_spectral: f64,
    #[arg(long, default_value_t = 40.0)]
    pub(super) expand_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    pub(super) expand_min_neighbor: f64,
    #[arg(long, default_value_t = 0.60)]
    pub(super) expand_min_corr: f64,
    #[arg(long, default_value_t = 4.5)]
    pub(super) expand_max_residual: f64,
    #[arg(long, default_value_t = 8.0)]
    pub(super) expand_angle_error: f64,
    #[arg(long, default_value_t = 12.0)]
    pub(super) expand_translation_error: f64,
    #[arg(long, default_value_t = 20.0)]
    pub(super) expand_spectral_weight: f64,
    #[arg(long, default_value_t = 2)]
    pub(super) ncc_step: usize,
    #[arg(long, default_value_t = 20)]
    pub(super) ncc_min_pixels: usize,
    #[arg(long, default_value_t = 50.0)]
    pub(super) ncc_weight: f64,
    #[arg(long, default_value_t = 1)]
    pub(super) jobs: usize,
    /// Accepted for compatibility; Rayon schedules work dynamically.
    #[arg(long, default_value_t = 8)]
    pub(super) chunksize: usize,
    #[arg(long, default_value_t = 5.0)]
    pub(super) audit_max_angle: f64,
    #[arg(long, default_value_t = 8.0)]
    pub(super) audit_max_translation: f64,
    #[arg(long)]
    pub(super) no_place_components: bool,
    /// Suppress feature, descriptor-bit, and spectral visualization sheets.
    #[arg(long)]
    pub(super) no_descriptor_visuals: bool,
    #[arg(long)]
    pub(super) descriptor_visuals: bool,
    #[arg(long, default_value_t = 32)]
    pub(super) descriptor_visual_limit: usize,
    /// Include experimental 98th-percentile contact peak/low PNGs in descriptor galleries.
    #[arg(long)]
    pub(super) depth_band_visuals: bool,
    /// Internal report-only metadata used by benchmark-generated per-run
    /// reports. This is intentionally not a CLI argument.
    #[arg(skip)]
    pub(super) reproduce_command: Option<String>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicSimArgs {
    #[command(flatten)]
    pub(super) options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-sim")]
    pub(super) output_dir: PathBuf,
    #[arg(long)]
    pub(super) identity: Option<String>,
    #[arg(long, default_value_t = 1)]
    pub(super) seed: u64,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    pub(super) params: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBatchArgs {
    #[command(flatten)]
    pub(super) options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-batch")]
    pub(super) output_dir: PathBuf,
    #[arg(long)]
    pub(super) identity: Vec<String>,
    #[arg(long, default_value_t = 10)]
    pub(super) identities: usize,
    #[arg(long, default_value_t = 1)]
    pub(super) batch_seed: u64,
    #[arg(long, default_value = "1,2,3")]
    pub(super) seeds: String,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    pub(super) params: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBenchmarkArgs {
    #[command(flatten)]
    pub(super) options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-benchmark")]
    pub(super) output_dir: PathBuf,
    #[arg(long)]
    pub(super) identity: Vec<String>,
    #[arg(long, default_value_t = 3)]
    pub(super) identities: usize,
    #[arg(long, default_value_t = 1)]
    pub(super) batch_seed: u64,
    #[arg(long, default_value = "1,2,3")]
    pub(super) seeds: String,
    #[arg(long, value_enum, default_value_t = MosaicBenchmarkSuite::Core)]
    pub(super) suite: MosaicBenchmarkSuite,
    /// Number of independent benchmark runs to execute concurrently.
    #[arg(long, default_value_t = 1)]
    pub(super) benchmark_jobs: usize,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    pub(super) params: Option<PathBuf>,
    /// Write full per-run mosaic artifacts instead of only benchmark CSV/report.
    #[arg(long)]
    pub(super) run_artifacts: bool,
    /// Optional aggregate gate: minimum edge precision across all benchmark runs.
    #[arg(long)]
    pub(super) min_edge_precision: Option<f64>,
    /// Optional aggregate gate: minimum edge recall across all benchmark runs.
    #[arg(long)]
    pub(super) min_edge_recall: Option<f64>,
    /// Optional aggregate gate: maximum bad accepted edges across all benchmark runs.
    #[arg(long)]
    pub(super) max_bad_accepted_edges: Option<usize>,
    /// Optional macro gate: minimum mean recoverable component recall.
    #[arg(long)]
    pub(super) min_recoverable_component_recall: Option<f64>,
    /// Optional macro gate: minimum mean reconstruction IoU.
    #[arg(long)]
    pub(super) min_reconstruction_iou: Option<f64>,
    /// Optional macro gate: minimum mean qualified patch recall.
    #[arg(long)]
    pub(super) min_qualified_patch_recall: Option<f64>,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBaselineCompareArgs {
    /// Baseline mosaic-benchmark-summary.csv.
    #[arg(long)]
    pub(super) baseline: PathBuf,
    /// Current mosaic-benchmark-summary.csv to compare.
    #[arg(long)]
    pub(super) current: PathBuf,
    /// Directory for comparison CSV/report outputs.
    #[arg(long)]
    pub(super) output_dir: PathBuf,
    /// Maximum allowed bad accepted edge increase, per run and aggregate.
    #[arg(long, default_value_t = 0)]
    pub(super) max_bad_accepted_edge_increase: isize,
    /// Maximum allowed per-run edge precision drop.
    #[arg(long, default_value_t = 0.0)]
    pub(super) max_edge_precision_drop: f64,
    /// Maximum allowed per-run edge recall drop.
    #[arg(long, default_value_t = 0.0)]
    pub(super) max_edge_recall_drop: f64,
    /// Maximum allowed per-run recoverable component recall drop.
    #[arg(long, default_value_t = 0.0)]
    pub(super) max_recoverable_component_recall_drop: f64,
    /// Maximum allowed per-run reconstruction IoU drop.
    #[arg(long, default_value_t = 0.0)]
    pub(super) max_reconstruction_iou_drop: f64,
    /// Maximum allowed per-run qualified patch recall drop.
    #[arg(long, default_value_t = 0.0)]
    pub(super) max_qualified_patch_recall_drop: f64,
    /// Treat graph signature changes as failures instead of diagnostics.
    #[arg(long)]
    pub(super) fail_on_graph_signature_change: bool,
    /// Do not fail when a baseline run is absent from the current summary.
    #[arg(long)]
    pub(super) allow_missing_runs: bool,
    /// Do not fail when current summary contains runs absent from the baseline.
    #[arg(long)]
    pub(super) allow_new_runs: bool,
}

#[derive(Clone, Debug)]
pub(super) struct SourceImage {
    pub(super) path: PathBuf,
    pub(super) identity: String,
}

#[derive(Clone)]
pub(super) struct RawPatch {
    pub(super) index: usize,
    pub(super) name: String,
    pub(super) identity: String,
    pub(super) source_path: PathBuf,
    pub(super) center_x: f64,
    pub(super) center_y: f64,
    pub(super) rotation_degrees: f64,
    pub(super) image: GrayImage,
}

pub(super) struct MosaicPatch {
    pub(super) raw: RawPatch,
    pub(super) foreground: GrayImage,
    pub(super) foreground_coverage: f64,
    pub(super) normalized: GrayImage,
    pub(super) enhanced: GrayImage,
    pub(super) gabor_visual: GrayImage,
    pub(super) topology_binary: GrayImage,
    pub(super) topology_binary_cleaned: GrayImage,
    pub(super) topology_uncertainty: GrayImage,
    pub(super) topology_raw_skeleton_high_res: GrayImage,
    pub(super) topology_skeleton: GrayImage,
    pub(super) topology_effective_adjacency_edges_high_res: Vec<(usize, usize)>,
    pub(super) topology_ridge_map: RidgeMap,
    pub(super) topology_junction_candidates: Vec<RidgeTopologyEvent>,
    pub(super) topology_junction_rejections: Vec<TopologyJunctionRejection>,
    pub(super) topology_trace_mask: GrayImage,
    pub(super) topology_trace_junction_candidates: Vec<RidgeTopologyEvent>,
    pub(super) topology_endpoints: Vec<RidgeTopologyEndpoint>,
    pub(super) topology: Vec<RidgeTopologyEvent>,
    pub(super) ridgemap_topology_endpoints: Vec<RidgeTopologyEndpoint>,
    pub(super) ridgemap_topology: Vec<RidgeTopologyEvent>,
    pub(super) ridgemap_topology_diagnostics: Vec<RidgeMapTopologyDiagnostic>,
    pub(super) topology_soft: Vec<SoftTopologyEvent>,
    pub(super) ridgemap_topology_soft: Vec<SoftTopologyEvent>,
    pub(super) topology_orientation: Vec<f64>,
    pub(super) topology_coherence: Vec<f64>,
    pub(super) features: Vec<Feature>,
}

pub(super) struct SimulationResult {
    pub(super) patches: Vec<MosaicPatch>,
    pub(super) edges: Vec<MosaicEdge>,
    pub(super) contact_blob_promotion_audit: Vec<ContactBlobPromotionAudit>,
    pub(super) poses: Vec<Option<SimilarityTransform>>,
    pub(super) ground_truth: Vec<SimilarityTransform>,
    pub(super) coverage: CoverageMetrics,
    pub(super) edge_audit: EdgeAuditMetrics,
    pub(super) graph_signature: u64,
    pub(super) runtime_seconds: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct ContactBlobPromotionAudit {
    pub(super) promoted: bool,
    pub(super) refinement_attempted: bool,
    pub(super) refinement_rejection_reason: String,
    pub(super) angle_refined: bool,
    pub(super) ridge_samples: usize,
    pub(super) ridge_weight: f64,
    pub(super) raw_correction_degrees: f64,
    pub(super) applied_correction_degrees: f64,
    pub(super) rms_before_degrees: f64,
    pub(super) rms_after_degrees: f64,
    pub(super) support_matches_before: usize,
    pub(super) support_matches_after: usize,
    pub(super) weighted_support_before: f64,
    pub(super) weighted_support_after: f64,
    pub(super) refined_support_matches: usize,
    pub(super) refined_weighted_support: f64,
    pub(super) refined_mean_anchor_error: f64,
    pub(super) refined_mean_relative_error: f64,
    pub(super) refined_mean_orientation_error_degrees: f64,
}

#[derive(Clone)]
pub(super) struct TopologyPromotionDiagnostic {
    pub(super) case_name: String,
    pub(super) run_id: String,
    pub(super) identity: String,
    pub(super) seed: u64,
    pub(super) a: String,
    pub(super) b: String,
    pub(super) correct: bool,
    pub(super) truth_overlap_ratio: f64,
    pub(super) gt_angle_error_degrees: f64,
    pub(super) gt_translation_error: f64,
    pub(super) inliers: usize,
    pub(super) average_hamming: f64,
    pub(super) average_spectral: f64,
    pub(super) residual_rms: f64,
    pub(super) inlier_spread: f64,
    pub(super) orientation_rms_degrees: f64,
    pub(super) pair_distance_rms: f64,
    pub(super) estimated_overlap_ratio: f64,
    pub(super) neighbor_consistency: f64,
    pub(super) neighbor_hits: usize,
    pub(super) neighbor_total: usize,
    pub(super) geometry_score: f64,
    pub(super) score: f64,
    pub(super) angle_degrees: f64,
    pub(super) tx: f64,
    pub(super) ty: f64,
    pub(super) topology_support: usize,
    pub(super) topology_weighted_support: usize,
    pub(super) topology_combined_weighted_support: f64,
    pub(super) ending_support: usize,
    pub(super) bifurcation_support: usize,
    pub(super) gap_support: usize,
    pub(super) ordinary_endpoint_support: usize,
    pub(super) anchor_descriptor_matches: usize,
    pub(super) anchor_descriptor_weighted_support: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CoverageMetrics {
    pub(super) source_capture_coverage: f64,
    pub(super) source_placed_coverage: f64,
    pub(super) recoverable_coverage: f64,
    pub(super) reconstruction_iou: f64,
    pub(super) placement_precision: f64,
    pub(super) largest_component_foreground_ratio: f64,
    pub(super) qualified_patches: usize,
    pub(super) placed_qualified_patches: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct EdgeAuditMetrics {
    pub(super) overlapping_pairs: usize,
    pub(super) correct_accepted_edges: usize,
    pub(super) bad_accepted_edges: usize,
    pub(super) topology_promoted_edges: usize,
    pub(super) correct_topology_promoted_edges: usize,
    pub(super) bad_topology_promoted_edges: usize,
    pub(super) topology_promotion_precision: f64,
    pub(super) topology_promotion_recall_gain: f64,
    pub(super) edge_precision: f64,
    pub(super) edge_recall: f64,
    pub(super) ground_truth_largest_component: usize,
    pub(super) correct_largest_component: usize,
    pub(super) recoverable_component_recall: f64,
}
