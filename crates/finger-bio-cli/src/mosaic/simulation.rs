use std::collections::VecDeque;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::time::Instant;

use finger_bio_core::{
    DescriptorEvidence, EdgeAcceptanceConfig, EdgeEvidenceContext, EdgeEvidenceVector,
    EdgeMeasurementConfig, FeatureConfig, ForegroundConfig, MatchConfig, MosaicEdge, PatchEvidence,
    SimilarityTransform, apply_combined_topology_promotion, apply_edge_acceptance,
    apply_probabilistic_promotion, connected_components, extract_features, measure_descriptor_edge,
    measure_mosaic_edge, ridgemap_derived_endpoints, ridgemap_derived_soft_topology,
    ridgemap_derived_topology, ridgemap_topology_diagnostics,
};
use rand::prelude::*;
use rayon::prelude::*;

use super::AppResult;
use super::contact_blobs::{apply_contact_blob_promotion, contact_blob_support_summary};
use super::metrics::{coverage_metrics, edge_audit_metrics};
use super::output::{
    render_mosaic, write_edges_csv, write_patch_corpus, write_patches_csv, write_report,
};
use super::ridge_refinement::apply_accepted_edge_ridge_refinement;
use super::sampling::{patch_to_source_transform, sample_patches};
use super::sources::{choose_source, discover_sources, load_source};
use super::topology_diagnostics::{
    mosaic_topology_evidence, write_topology_promotion_diagnostics_csv,
};
use super::types::{ContactBlobPromotionAudit, MosaicOptions, MosaicPatch, SimulationResult};
use super::visuals::write_mosaic_feature_visualizations;
use crate::topology_common::{
    topology_anchor_descriptors_for, topology_anchors_by_item, topology_promotion_config,
};
use finger_bio_core::topology_hypothesis_stats;

pub(super) fn run_simulation(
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
                let ridgemap_topology = ridgemap_derived_topology(
                    &extraction.topology_ridge_map,
                    raw.image.dimensions(),
                );
                let ridgemap_topology_endpoints = ridgemap_derived_endpoints(
                    &extraction.topology_ridge_map,
                    raw.image.dimensions(),
                );
                let ridgemap_topology_soft = ridgemap_derived_soft_topology(
                    &extraction.topology_ridge_map,
                    &ridgemap_topology_endpoints,
                );
                let ridgemap_topology_diagnostics = ridgemap_topology_diagnostics(
                    &extraction.topology_ridge_map,
                    raw.image.dimensions(),
                );
                Ok(MosaicPatch {
                    raw,
                    foreground: extraction.foreground,
                    foreground_coverage: extraction.foreground_coverage,
                    normalized: extraction.normalized,
                    enhanced: extraction.gabor,
                    gabor_visual: extraction.gabor_masked,
                    topology_binary: extraction.topology_binary,
                    topology_binary_cleaned: extraction.topology_binary_cleaned,
                    topology_uncertainty: extraction.topology_uncertainty,
                    topology_raw_skeleton_high_res: extraction.topology_raw_skeleton_high_res,
                    topology_skeleton: extraction.topology_skeleton,
                    topology_effective_adjacency_edges_high_res: extraction
                        .topology_effective_adjacency_edges_high_res,
                    topology_ridge_map: extraction.topology_ridge_map,
                    topology_junction_candidates: extraction.topology_junction_candidates,
                    topology_junction_rejections: extraction.topology_junction_rejections,
                    topology_trace_mask: extraction.topology_trace_mask,
                    topology_trace_junction_candidates: extraction
                        .topology_trace_junction_candidates,
                    topology_endpoints: extraction.topology_endpoints,
                    topology: extraction.topology,
                    ridgemap_topology_endpoints,
                    ridgemap_topology,
                    ridgemap_topology_diagnostics,
                    topology_soft: extraction.topology_soft,
                    ridgemap_topology_soft,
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
        let evidence = mosaic_topology_evidence(&patches, options);
        apply_combined_topology_promotion(
            &evidence,
            &mut edges,
            measurement,
            topology_promotion_config(),
        );
    }
    let mut contact_blob_promotion_audit = vec![ContactBlobPromotionAudit::default(); edges.len()];
    if options.enable_contact_blob_promotion {
        apply_contact_blob_promotion(&patches, &mut edges, &mut contact_blob_promotion_audit);
    }
    if options.enable_probabilistic_promotion {
        apply_mosaic_probabilistic_promotion(&patches, options, &mut edges);
    }
    apply_accepted_edge_ridge_refinement(&patches, &mut edges, &contact_blob_promotion_audit);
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
        contact_blob_promotion_audit,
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

fn apply_mosaic_probabilistic_promotion(
    patches: &[MosaicPatch],
    options: &MosaicOptions,
    edges: &mut [MosaicEdge],
) {
    let evidence = mosaic_topology_evidence(patches, options);
    let config = topology_promotion_config();
    let anchors = topology_anchor_descriptors_for(&evidence);
    let anchors_by_patch = topology_anchors_by_item(patches.len(), &anchors);
    let vectors: Vec<_> = edges
        .iter()
        .map(|edge| {
            let topology = topology_hypothesis_stats(
                &evidence,
                &anchors_by_patch,
                edge.a,
                edge.b,
                edge.transform_ab,
                config,
            );
            let contact = contact_blob_support_summary(patches, edge.a, edge.b, edge.transform_ab);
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
    apply_probabilistic_promotion(edges, &vectors, 0.45, 0.60);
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
        topology_thinning: options.topology_thinning.into(),
        topology_thinning_scale: options.topology_thinning_scale,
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
        write_mosaic_feature_visualizations(&result.patches, &descriptor_dir, options)?;
    }
    write_patch_corpus(output, result)?;
    let ground_truth: Vec<_> = result.ground_truth.iter().copied().map(Some).collect();
    render_mosaic(&result.patches, &ground_truth)?
        .save_pgm(output.join("mosaic-ground-truth.pgm"))?;
    render_mosaic(&result.patches, &result.poses)?.save_pgm(output.join("mosaic-estimated.pgm"))?;
    write_patches_csv(output, result)?;
    write_edges_csv(output, result, options)?;
    write_topology_promotion_diagnostics_csv(output, result, options)?;
    write_report(output, result, options, descriptor_visuals)?;
    Ok(())
}
