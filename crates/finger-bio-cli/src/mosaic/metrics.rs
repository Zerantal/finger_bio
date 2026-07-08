use std::collections::VecDeque;

use finger_bio_core::{
    GrayImage, ImageDimensions, MosaicEdge, SimilarityTransform, connected_components,
    patch_overlap_ratio, ridge_foreground_confidence, transform_angle_error_degrees,
    transform_translation_error,
};

use super::{CoverageMetrics, EdgeAuditMetrics, MosaicOptions, MosaicPatch};

pub(super) fn coverage_metrics(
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

pub(super) const AUDIT_MIN_TRUTH_OVERLAP: f64 = 0.20;
pub(super) const AUDIT_FUZZY_TRUTH_OVERLAP: f64 = 0.19;

pub(super) fn edge_audit_metrics(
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
        let accepted_overlap = truth_overlap >= AUDIT_FUZZY_TRUTH_OVERLAP;
        let correct = accepted_overlap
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

pub(super) fn largest_adjacency_component(adjacency: &[Vec<usize>]) -> usize {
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

pub(super) fn foreground_union(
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

pub(super) fn soft_intersection(first: &[f64], second: &[f64]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(first, second)| first.min(*second))
        .sum()
}

pub(super) fn soft_union(first: &[f64], second: &[f64]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(first, second)| first.max(*second))
        .sum()
}

pub(super) fn safe_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator <= f64::EPSILON {
        0.0
    } else {
        numerator / denominator
    }
}
