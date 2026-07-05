#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::VecDeque;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};

use crate::stitch::StitchParams;
use finger_bio_core::{
    AnchorDescriptorSupport, DescriptorEvidence, DescriptorMode, EdgeAcceptanceConfig,
    EdgeEvidenceKind, EdgeMeasurementConfig, FT9201_IMAGE_DIMENSIONS, Feature, FeatureConfig,
    ForegroundConfig, GrayImage, MatchConfig, MosaicEdge, PatchEvidence, RansacHypothesis,
    RidgeEndpointClass, RidgeTopologyEndpoint, RidgeTopologyEvent, RidgeTopologyKind,
    SimilarityTransform, SoftTopologyEvent, SoftTopologyKind, TopologyAnchorDescriptor,
    TopologyAnchorKind, TopologyHypothesisStats, TopologyJunctionRejection,
    TopologyJunctionRejectionReason, TopologyPatchEvidence, TopologyPolarity,
    TopologyPromotionConfig, apply_combined_topology_promotion, apply_edge_acceptance,
    average_hamming_distance, axial_angle_delta, circular_direction_error, connected_components,
    endpoint_topology_transform_support, feature_spread, match_features, measure_descriptor_edge,
    measure_mosaic_edge, ransac_similarity, topology_anchor_descriptors, topology_anchor_kind_name,
    topology_anchor_sample_position, topology_anchor_transform_support, topology_anchors_by_patch,
    topology_combined_weighted_support, topology_hypothesis_stats, topology_transform_support,
    topology_weighted_support, transform_angle_error_degrees, transform_translation_error,
};

mod discovery;
mod hypothesis_diagnostics;
mod mosaic_output;
mod output;
mod topology_eval;
mod verify;
mod visuals;

use discovery::*;
use hypothesis_diagnostics::*;
use mosaic_output::*;
use output::*;
pub use topology_eval::run_topology_eval_command;
pub use verify::{FrameVerifyArgs, run_frame_verify_command};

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

fn frame_topology_evidence(frames: &[FrameInput]) -> Vec<TopologyPatchEvidence<'_>> {
    frames
        .iter()
        .enumerate()
        .map(|(index, frame)| TopologyPatchEvidence {
            index,
            dimensions: frame.raw.dimensions(),
            features: &frame.features,
            topology_binary: &frame.topology_binary,
            topology_events: &frame.topology,
            topology_endpoints: &frame.topology_endpoints,
            topology_orientation: &frame.topology_orientation,
            topology_coherence: &frame.topology_coherence,
        })
        .collect()
}

fn frame_topology_promotion_config() -> TopologyPromotionConfig {
    TopologyPromotionConfig::default()
}

fn frame_topology_anchor_descriptors(frames: &[FrameInput]) -> Vec<TopologyAnchorDescriptor> {
    let evidence = frame_topology_evidence(frames);
    topology_anchor_descriptors(&evidence, frame_topology_promotion_config())
}

fn frame_topology_anchors_by_frame(
    frames: &[FrameInput],
    descriptors: &[TopologyAnchorDescriptor],
) -> Vec<Vec<TopologyAnchorDescriptor>> {
    topology_anchors_by_patch(frames.len(), descriptors)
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
        let evidence = frame_topology_evidence(frames);
        apply_combined_topology_promotion(
            &evidence,
            &mut edges,
            measurement,
            frame_topology_promotion_config(),
        );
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

fn apply_topology_anchor_corroboration(frames: &[FrameInput], edges: &mut [MosaicEdge]) {
    let anchor_descriptors = frame_topology_anchor_descriptors(frames);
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

fn frame_name(index: usize) -> String {
    frame_name_from_index(index)
}

fn frame_name_from_index(index: usize) -> String {
    format!("patch-{:03}", index + 1)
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
