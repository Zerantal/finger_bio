#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::struct_excessive_bools,
    clippy::too_many_lines
)]

use std::fs;
use std::path::{Path, PathBuf};

#[cfg(test)]
use crate::common::shell_quote;
use crate::common::{AppResult, parse_seeds, safe_name};
use finger_bio_core::{
    GrayImage, ImageDimensions, MosaicEdge, SimilarityTransform, clamp_u8, connected_components,
    patch_overlap_ratio, sample_bilinear_or, transform_angle_error_degrees,
    transform_translation_error,
};
use rand::prelude::*;
use rand_distr::{Distribution, Normal};

mod benchmark;
mod contact_blobs;
mod metrics;
mod output;
mod ridge_refinement;
mod sampling;
mod simulation;
mod sources;
mod topology_diagnostics;
mod types;
mod visuals;

use benchmark::*;
pub use benchmark::{run_baseline_compare_command, run_benchmark_command};
use contact_blobs::*;
use metrics::*;
use output::*;
use ridge_refinement::*;
#[cfg(test)]
use sampling::grid_centers;
use simulation::*;
use sources::*;
use topology_diagnostics::*;
use types::*;
pub use types::{MosaicBaselineCompareArgs, MosaicBatchArgs, MosaicBenchmarkArgs, MosaicSimArgs};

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

fn validate_options(options: &MosaicOptions) -> AppResult<()> {
    if options.patch_width == 0 || options.patch_height == 0 {
        return Err("patch dimensions must be positive".into());
    }
    if options.jobs == 0 || options.chunksize == 0 {
        return Err("jobs and chunksize must be positive".into());
    }
    if options.topology_thinning_scale == 0 {
        return Err("topology-thinning-scale must be positive".into());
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
            enable_contact_blob_promotion: false,
            use_ridgemap_topology: false,
            use_legacy_topology: false,
            topology_thinning: TopologyThinningChoice::ZhangSuen,
            topology_thinning_scale: 1,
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
            depth_band_visuals: false,
            reproduce_command: None,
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
            topology_binary_cleaned: raw_image.clone(),
            topology_uncertainty: raw_image.clone(),
            topology_raw_skeleton_high_res: raw_image.clone(),
            topology_skeleton: raw_image.clone(),
            topology_effective_adjacency_edges_high_res: Vec::new(),
            topology_ridge_map: finger_bio_core::RidgeMap::new(),
            topology_junction_candidates: Vec::new(),
            topology_junction_rejections: Vec::new(),
            topology_trace_mask: raw_image.clone(),
            topology_trace_junction_candidates: Vec::new(),
            topology_endpoints: Vec::new(),
            topology: Vec::new(),
            ridgemap_topology_endpoints: Vec::new(),
            ridgemap_topology: Vec::new(),
            ridgemap_topology_diagnostics: Vec::new(),
            topology_soft: Vec::new(),
            ridgemap_topology_soft: Vec::new(),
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
