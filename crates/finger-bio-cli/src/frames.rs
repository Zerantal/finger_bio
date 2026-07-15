#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::fs;
use std::path::{Path, PathBuf};

use clap::Args;

use crate::common::AppResult;
#[cfg(test)]
use crate::common::shell_quote;
pub(crate) use crate::common::{
    DescriptorChoice as FrameDescriptorChoice, feature_config_for_descriptor,
    program_arguments_report, topology_thinning_choice_name, yes_no,
};
use crate::common::{FrameFeatureOptions, TopologyThinningChoice, frame_feature_config};
use crate::stitch::StitchParams;
pub(crate) use crate::topology_common::{
    topology_anchor_descriptors_for, topology_anchors_by_item, topology_promotion_config,
};
use finger_bio_core::{
    AnchorDescriptorSupport, DescriptorEvidence, DescriptorRarity, EdgeAcceptanceConfig,
    EdgeEvidenceContext, EdgeEvidenceKind, EdgeEvidenceVector, EdgeMeasurementConfig,
    FT9201_IMAGE_DIMENSIONS, Feature, FeatureConfig, GrayImage, HAND_TUNED_EDGE_PROBABILITY_MODEL,
    MatchConfig, MosaicEdge, PatchEvidence, RansacHypothesis, RidgeBoundarySide, RidgeCourse,
    RidgeCourseKind, RidgeEndpointClass, RidgeMapTopologyDiagnosticReason,
    RidgeMapTopologyDiagnosticStatus, RidgeNodeId, RidgeNodeKind, RidgeTopologyEndpoint,
    RidgeTopologyEvent, RidgeTopologyKind, RidgeTopologyRole, SimilarityTransform,
    SoftTopologyEvent, SoftTopologyKind, TopologyAnchorDescriptor, TopologyAnchorKind,
    TopologyHypothesisStats, TopologyJunctionRejection, TopologyJunctionRejectionReason,
    TopologyPatchEvidence, TopologyPolarity, VerificationPolicy, apply_combined_topology_promotion,
    apply_edge_acceptance, apply_probabilistic_promotion, average_hamming_distance,
    axial_angle_delta, best_probe_pose_support, connected_components, descriptor_rarity_weight,
    endpoint_topology_transform_support, feature_spread, match_features, measure_descriptor_edge,
    measure_mosaic_edge, ransac_similarity, soft_hard_bifurcation_transform_support,
    soft_topology_transform_support, topology_anchor_kind_name, topology_anchor_sample_position,
    topology_anchor_transform_support, topology_combined_weighted_support,
    topology_hypothesis_stats, topology_transform_support, topology_weighted_support,
    verification_rarity_evidence,
};

mod coverage;
mod discovery;
mod ground_truth;
mod hypothesis_diagnostics;
mod mosaic_output;
mod output;
mod placement;
mod ridge_courses;
mod topology_eval;
mod verify;
mod visuals;

use coverage::*;
pub use coverage::{CoverageAnalyzeArgs, run_coverage_analyze_command};
pub(crate) use discovery::FrameInput;
use discovery::*;
use ground_truth::*;
use hypothesis_diagnostics::*;
use mosaic_output::*;
use output::*;
use placement::*;
use ridge_courses::*;
pub use topology_eval::run_topology_eval_command;
pub use verify::{FrameVerifyArgs, run_frame_verify_command};
pub(crate) use visuals::{
    write_descriptor_flow_markdown, write_descriptor_index_markdown,
    write_frame_feature_visualizations,
};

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
const CONTACT_BLOB_PROMOTE_MIN_INLIERS: usize = 4;
const CONTACT_BLOB_PROMOTE_MAX_HAMMING: f64 = 32.0;
const CONTACT_BLOB_PROMOTE_MAX_RESIDUAL: f64 = 4.0;
const CONTACT_BLOB_PROMOTE_MAX_ORIENTATION_RMS_DEGREES: f64 = 5.0;
const CONTACT_BLOB_PROMOTE_MIN_SPREAD: f64 = 8.0;
const CONTACT_BLOB_PROMOTE_FUZZY_MIN_SPREAD: f64 = 7.5;
const CONTACT_BLOB_PROMOTE_FUZZY_MIN_MATCHES: usize = 6;
const CONTACT_BLOB_PROMOTE_FUZZY_MIN_WEIGHTED_SUPPORT: f64 = 4.0;
const CONTACT_BLOB_PROMOTE_FUZZY_MAX_CENTROID_ERROR: f64 = 2.5;
const CONTACT_BLOB_PROMOTE_MIN_GEOMETRY: f64 = 60.0;
const CONTACT_BLOB_PROMOTE_FUZZY_MIN_GEOMETRY: f64 = 55.0;
const FRAME_STITCH_MOSAIC_RENDER_SCALE: usize = 4;
const PROBABILISTIC_PROMOTION_MIN: f64 = 0.10;
const PROBABILISTIC_PROMOTION_MAX: f64 = 0.80;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TopologyFeatureSource {
    Legacy,
    RidgeMap,
}

fn topology_feature_source_name(source: TopologyFeatureSource) -> &'static str {
    match source {
        TopologyFeatureSource::Legacy => "legacy",
        TopologyFeatureSource::RidgeMap => "ridgemap",
    }
}

fn topology_events_for_frame(
    frame: &FrameInput,
    source: TopologyFeatureSource,
) -> &[RidgeTopologyEvent] {
    match source {
        TopologyFeatureSource::Legacy => &frame.topology,
        TopologyFeatureSource::RidgeMap => &frame.ridgemap_topology,
    }
}

fn topology_endpoints_for_frame(
    frame: &FrameInput,
    source: TopologyFeatureSource,
) -> &[RidgeTopologyEndpoint] {
    match source {
        TopologyFeatureSource::Legacy => &frame.topology_endpoints,
        TopologyFeatureSource::RidgeMap => &frame.ridgemap_endpoints,
    }
}

fn topology_soft_for_frame(
    frame: &FrameInput,
    source: TopologyFeatureSource,
) -> &[SoftTopologyEvent] {
    match source {
        TopologyFeatureSource::Legacy => &frame.topology_soft,
        TopologyFeatureSource::RidgeMap => &frame.ridgemap_soft_topology,
    }
}

fn topology_polarity_name(value: TopologyPolarity) -> &'static str {
    match value {
        TopologyPolarity::DarkLines => "dark-lines",
        TopologyPolarity::BrightLines => "bright-lines",
    }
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
    /// Binary thinning algorithm used to reduce topology bands to skeleton courses.
    #[arg(long, value_enum, default_value_t = TopologyThinningChoice::ZhangSuen)]
    topology_thinning: TopologyThinningChoice,
    /// Nearest-neighbour scale factor applied before topology thinning.
    #[arg(long, default_value_t = 1)]
    topology_thinning_scale: usize,
    /// Legacy mode: allow enhanced frame pixels to validate descriptor matches.
    #[arg(long)]
    image_assisted: bool,
    /// Experimental: allow combined hard-topology plus anchored ridge-flow
    /// support to promote otherwise rejected descriptor-only edges.
    #[arg(long)]
    enable_combined_topology_promotion: bool,
    /// Compatibility alias: RidgeMap topology is now the default.
    #[arg(long)]
    use_ridgemap_topology: bool,
    /// Use the legacy topology event extractor instead of RidgeMap topology.
    #[arg(long)]
    use_legacy_topology: bool,
    /// Experimental: allow anchor-relative contact-blob constellations to
    /// promote near-miss descriptor geometry edges.
    #[arg(long)]
    enable_contact_blob_promotion: bool,
    /// Experimental: promote safe descriptor near-misses in the hand-tuned
    /// probability band [0.45, 0.60].
    #[arg(long)]
    enable_probabilistic_promotion: bool,
    /// Path to TOML configuration file with measurement and acceptance parameters.
    #[arg(long)]
    params: Option<PathBuf>,
    /// Manual overlap/transform CSV used only for evaluation reporting.
    #[arg(long)]
    ground_truth: Option<PathBuf>,
    /// Include experimental 98th-percentile contact peak/low PNGs in descriptor galleries.
    #[arg(long)]
    depth_band_visuals: bool,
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
    /// Binary thinning algorithm used to reduce topology bands to skeleton courses.
    #[arg(long, value_enum, default_value_t = TopologyThinningChoice::ZhangSuen)]
    topology_thinning: TopologyThinningChoice,
    /// Nearest-neighbour scale factor applied before topology thinning.
    #[arg(long, default_value_t = 1)]
    topology_thinning_scale: usize,
    /// Compatibility alias: RidgeMap topology is now the default.
    #[arg(long)]
    use_ridgemap_topology: bool,
    /// Evaluate legacy topology instead of RidgeMap-derived topology.
    #[arg(long)]
    use_legacy_topology: bool,
}

fn requested_topology_feature_source(
    use_legacy_topology: bool,
    _use_ridgemap_topology: bool,
) -> TopologyFeatureSource {
    if use_legacy_topology {
        TopologyFeatureSource::Legacy
    } else {
        TopologyFeatureSource::RidgeMap
    }
}

fn frame_topology_evidence(
    frames: &[FrameInput],
    source: TopologyFeatureSource,
) -> Vec<TopologyPatchEvidence<'_>> {
    frames
        .iter()
        .enumerate()
        .map(|(index, frame)| TopologyPatchEvidence {
            index,
            dimensions: frame.raw.dimensions(),
            features: &frame.features,
            topology_binary: &frame.topology_binary,
            topology_events: match source {
                TopologyFeatureSource::Legacy => &frame.topology,
                TopologyFeatureSource::RidgeMap => &frame.ridgemap_topology,
            },
            topology_soft: topology_soft_for_frame(frame, source),
            topology_endpoints: match source {
                TopologyFeatureSource::Legacy => &frame.topology_endpoints,
                TopologyFeatureSource::RidgeMap => &frame.ridgemap_endpoints,
            },
            topology_orientation: &frame.topology_orientation,
            topology_coherence: &frame.topology_coherence,
        })
        .collect()
}

fn frame_topology_anchor_descriptors(
    frames: &[FrameInput],
    source: TopologyFeatureSource,
) -> Vec<TopologyAnchorDescriptor> {
    let evidence = frame_topology_evidence(frames, source);
    topology_anchor_descriptors_for(&evidence)
}

fn frame_topology_anchors_by_frame(
    frames: &[FrameInput],
    descriptors: &[TopologyAnchorDescriptor],
) -> Vec<Vec<TopologyAnchorDescriptor>> {
    topology_anchors_by_item(frames.len(), descriptors)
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
        frame_feature_config(
            arguments.descriptor_mode,
            FrameFeatureOptions {
                max_features: arguments.max_features,
                min_response_percentile: arguments.min_response_pct,
                min_coherence: arguments.min_coherence,
                nonmax_radius: arguments.nonmax_radius,
                ridge_foreground: arguments.ridge_foreground,
                topology_polarity,
                topology_thinning: arguments.topology_thinning,
                topology_thinning_scale: arguments.topology_thinning_scale,
            },
        ),
    )?;
    let params = if let Some(params_path) = &arguments.params {
        StitchParams::from_file(params_path)?
    } else {
        StitchParams::default()
    };
    let topology_feature_source = requested_topology_feature_source(
        arguments.use_legacy_topology,
        arguments.use_ridgemap_topology,
    );
    write_frame_stitch(
        &frames,
        &output_dir,
        &params,
        arguments.image_assisted,
        arguments.enable_combined_topology_promotion,
        topology_feature_source,
        arguments.enable_contact_blob_promotion,
        arguments.enable_probabilistic_promotion,
        topology_polarity,
        arguments.topology_thinning,
        arguments.topology_thinning_scale,
        arguments.ground_truth.as_deref(),
        arguments.depth_band_visuals,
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

fn resolve_output_dir(inputs: &[PathBuf], explicit: Option<&Path>) -> AppResult<PathBuf> {
    if let Some(explicit) = explicit {
        return Ok(explicit.to_path_buf());
    }
    if inputs.len() == 1 && inputs[0].is_dir() {
        return Ok(inputs[0].clone());
    }
    Ok(PathBuf::from("captures/frame-stitch"))
}

fn write_frame_stitch(
    frames: &[FrameInput],
    output_dir: &Path,
    params: &StitchParams,
    image_assisted: bool,
    enable_combined_topology_promotion: bool,
    topology_feature_source: TopologyFeatureSource,
    enable_contact_blob_promotion: bool,
    enable_probabilistic_promotion: bool,
    topology_polarity: TopologyPolarity,
    topology_thinning: TopologyThinningChoice,
    topology_thinning_scale: usize,
    ground_truth: Option<&Path>,
    depth_band_visuals: bool,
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
    apply_topology_anchor_corroboration(frames, &mut edges, topology_feature_source);
    if enable_combined_topology_promotion {
        let evidence = frame_topology_evidence(frames, topology_feature_source);
        apply_combined_topology_promotion(
            &evidence,
            &mut edges,
            measurement,
            topology_promotion_config(),
        );
    }
    if enable_contact_blob_promotion {
        apply_contact_blob_corroboration(frames, &mut edges);
    }
    if enable_probabilistic_promotion {
        apply_frame_probabilistic_promotion(frames, &mut edges, topology_feature_source);
    }
    apply_component_pose_ridge_flow_promotion(frames, &mut edges, acceptance_config);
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
    write_frame_patch_assets(
        frames,
        &patch_dir,
        &preprocessed_dir,
        &descriptor_dir,
        depth_band_visuals,
        topology_feature_source,
    )?;
    write_frame_patch_corpus(output_dir, frames)?;
    write_frame_patches_csv(output_dir, frames, &poses, &edges)?;
    write_frame_pairwise_csv(output_dir, frames, &edges, topology_feature_source)?;
    write_frame_topology_csv(output_dir, frames)?;
    write_frame_topology_endpoint_csv(output_dir, frames)?;
    write_frame_ridgemap_topology_csv(output_dir, frames)?;
    write_frame_ridgemap_topology_endpoint_csv(output_dir, frames)?;
    write_frame_soft_topology_csv(output_dir, frames)?;
    write_frame_ridgemap_soft_topology_csv(output_dir, frames)?;
    write_frame_ridgemap_topology_diagnostics_csv(output_dir, frames)?;
    write_frame_topology_junction_csv(output_dir, frames)?;
    write_frame_topology_rejection_csv(output_dir, frames)?;
    write_frame_topology_trace_junction_csv(output_dir, frames)?;
    write_frame_ridge_map_csvs(output_dir, frames)?;
    write_frame_ridge_course_vectors_csv(output_dir, frames)?;
    write_frame_topology_anchor_descriptor_csv(output_dir, frames, topology_feature_source)?;
    write_frame_topology_anchor_pairwise_csv(output_dir, frames, &edges, topology_feature_source)?;
    write_frame_topology_pairwise_csv(output_dir, frames, &edges, topology_feature_source)?;
    if depth_band_visuals {
        write_frame_contact_blob_csvs(output_dir, frames, &edges)?;
    }
    write_frame_topology_comparison_report(output_dir, frames, &edges, topology_feature_source)?;
    write_frame_hypothesis_csv(
        output_dir,
        frames,
        &edges,
        measurement.matching,
        measurement,
        topology_feature_source,
    )?;
    write_frame_topology_hypothesis_summary_csv(
        output_dir,
        frames,
        &edges,
        measurement.matching,
        measurement,
        topology_feature_source,
    )?;
    if let Some(ground_truth) = ground_truth {
        write_frame_ground_truth_report(
            output_dir,
            frames,
            &edges,
            ground_truth,
            topology_feature_source,
        )?;
    }
    write_frame_report(
        output_dir,
        frames,
        &poses,
        &edges,
        topology_polarity,
        topology_thinning,
        topology_thinning_scale,
        topology_feature_source,
    )?;
    write_frame_stitch_report(output_dir, frames, &poses, &edges)?;
    write_frame_expansion_diagnostics(output_dir, frames, &poses, &edges)?;
    let _ = (sheet_w, sheet_h);
    Ok(())
}

fn apply_topology_anchor_corroboration(
    frames: &[FrameInput],
    edges: &mut [MosaicEdge],
    source: TopologyFeatureSource,
) {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames, source);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchor_descriptors);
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

fn topology_anchor_corroboration_candidate(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && !edge.accepted
        && edge.inliers >= TOPOLOGY_ANCHOR_PROMOTE_MIN_INLIERS
        && edge.average_hamming <= TOPOLOGY_ANCHOR_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= TOPOLOGY_ANCHOR_PROMOTE_MAX_RESIDUAL
        && edge.inlier_spread >= TOPOLOGY_ANCHOR_PROMOTE_MIN_SPREAD
        && edge.geometry_score >= TOPOLOGY_ANCHOR_PROMOTE_MIN_GEOMETRY
        && edge.neighbor_consistency >= TOPOLOGY_ANCHOR_PROMOTE_MIN_NEIGHBOR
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

fn apply_contact_blob_corroboration(frames: &[FrameInput], edges: &mut [MosaicEdge]) {
    for edge in edges {
        if !contact_blob_corroboration_candidate(edge) {
            continue;
        }
        let support = contact_blob_support_summary(frames, edge.a, edge.b, edge.transform_ab);
        if contact_blob_support_promotes_edge(edge, &support) {
            edge.accepted = true;
            edge.provisional = true;
            edge.promotion_support = support.matches;
        }
    }
}

fn apply_frame_probabilistic_promotion(
    frames: &[FrameInput],
    edges: &mut [MosaicEdge],
    source: TopologyFeatureSource,
) {
    let topology_evidence = frame_topology_evidence(frames, source);
    let anchors = frame_topology_anchor_descriptors(frames, source);
    let anchors_by_frame = frame_topology_anchors_by_frame(frames, &anchors);
    let config = topology_promotion_config();
    let evidence: Vec<_> = edges
        .iter()
        .map(|edge| {
            let topology = topology_hypothesis_stats(
                &topology_evidence,
                &anchors_by_frame,
                edge.a,
                edge.b,
                edge.transform_ab,
                config,
            );
            let contact = contact_blob_support_summary(frames, edge.a, edge.b, edge.transform_ab);
            EdgeEvidenceVector::from_edge(
                edge,
                EdgeEvidenceContext {
                    topology_support: topology.topology_weighted_support as f64
                        + topology.soft_hard_weighted_support,
                    topology_anchor_support: topology.anchor_descriptor_weighted_support,
                    contact_blob_support: contact.weighted_support,
                    cycle_confirmed: edge.cycle_confirmed,
                },
            )
        })
        .collect();
    apply_probabilistic_promotion(
        edges,
        &evidence,
        PROBABILISTIC_PROMOTION_MIN,
        PROBABILISTIC_PROMOTION_MAX,
    );
}

fn contact_blob_corroboration_candidate(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && !edge.accepted
        && edge.inliers >= CONTACT_BLOB_PROMOTE_MIN_INLIERS
        && edge.average_hamming <= CONTACT_BLOB_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= CONTACT_BLOB_PROMOTE_MAX_RESIDUAL
        && edge.orientation_rms_degrees <= CONTACT_BLOB_PROMOTE_MAX_ORIENTATION_RMS_DEGREES
        && edge.inlier_spread >= CONTACT_BLOB_PROMOTE_FUZZY_MIN_SPREAD
        && edge.geometry_score >= CONTACT_BLOB_PROMOTE_FUZZY_MIN_GEOMETRY
}

fn contact_blob_support_promotes_edge(
    edge: &MosaicEdge,
    support: &ContactBlobSupportSummary,
) -> bool {
    if !contact_blob_support_promotable(support) {
        return false;
    }
    (edge.inlier_spread >= CONTACT_BLOB_PROMOTE_MIN_SPREAD
        && edge.geometry_score >= CONTACT_BLOB_PROMOTE_MIN_GEOMETRY)
        || (edge.inlier_spread >= CONTACT_BLOB_PROMOTE_FUZZY_MIN_SPREAD
            && edge.geometry_score >= CONTACT_BLOB_PROMOTE_FUZZY_MIN_GEOMETRY
            && support.matches >= CONTACT_BLOB_PROMOTE_FUZZY_MIN_MATCHES
            && support.weighted_support >= CONTACT_BLOB_PROMOTE_FUZZY_MIN_WEIGHTED_SUPPORT
            && support.mean_centroid_error <= CONTACT_BLOB_PROMOTE_FUZZY_MAX_CENTROID_ERROR)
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
        RidgeTopologyKind::Spur => "spur",
        RidgeTopologyKind::Gap => "gap",
    }
}

fn frame_name(index: usize) -> String {
    frame_name_from_index(index)
}

fn frame_name_from_index(index: usize) -> String {
    format!("patch-{:03}", index + 1)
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
        assert_eq!(
            (support.ending, support.bifurcation, support.gap),
            (1, 1, 0)
        );
        assert!(support.mean_position_error < 1.0e-9);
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
}
