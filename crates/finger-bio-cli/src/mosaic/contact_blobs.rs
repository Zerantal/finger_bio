use std::collections::VecDeque;

use finger_bio_core::{EdgeEvidenceKind, MosaicEdge};

use crate::common::{CONTACT_BLOB_MAX_PER_MASK, CONTACT_BLOB_MIN_AREA};

use super::{ContactBlobPromotionAudit, MosaicPatch, SimilarityTransform, ridge_angle_refinement};

const CONTACT_BLOB_STABLE_MAX_CENTROID_ERROR: f64 = 4.0;

const CONTACT_BLOB_PROMOTE_MIN_INLIERS: usize = 4;
const CONTACT_BLOB_PROMOTE_MAX_HAMMING: f64 = 32.0;
const CONTACT_BLOB_PROMOTE_MAX_RESIDUAL: f64 = 4.0;
const CONTACT_BLOB_PROMOTE_MAX_ORIENTATION_RMS_DEGREES: f64 = 5.0;
const CONTACT_BLOB_PROMOTE_MIN_SPREAD: f64 = 8.0;
const CONTACT_BLOB_PROMOTE_MIN_GEOMETRY: f64 = 60.0;
const CONTACT_BLOB_PROMOTE_MAX_PAIR_DISTANCE_RMS: f64 = 3.5;
const CONTACT_BLOB_REFINE_MIN_RIDGE_RMS_DEGREES: f64 = 5.0;
const CONTACT_BLOB_REFINE_MIN_RIDGE_RMS_IMPROVEMENT_DEGREES: f64 = 0.5;
const CONTACT_BLOB_REFINE_MIN_MATCHES: usize = 3;
const CONTACT_BLOB_REFINE_MIN_WEIGHTED_SUPPORT: f64 = 1.20;

const CONTACT_MASKS: [ContactMaskSpec; 2] = [
    ContactMaskSpec::new("contact-peak-98th", ContactMaskKind::Peak, 0.98),
    ContactMaskSpec::new("contact-low-98th", ContactMaskKind::Low, 0.98),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ContactMaskKind {
    Peak,
    Low,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ContactMaskSpec {
    name: &'static str,
    kind: ContactMaskKind,
    percentile: f64,
}

impl ContactMaskSpec {
    const fn new(name: &'static str, kind: ContactMaskKind, percentile: f64) -> Self {
        Self {
            name,
            kind,
            percentile,
        }
    }

    fn threshold_percentile(self) -> f64 {
        match self.kind {
            ContactMaskKind::Peak => self.percentile,
            ContactMaskKind::Low => 1.0 - self.percentile,
        }
    }

    fn selects(self, value: u8, threshold: u8) -> bool {
        match self.kind {
            ContactMaskKind::Peak => value >= threshold,
            ContactMaskKind::Low => value <= threshold,
        }
    }
}

#[derive(Clone, Debug)]
struct ContactBlob {
    mask: ContactMaskSpec,
    centroid_x: f64,
    centroid_y: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::mosaic) struct ContactBlobSupportSummary {
    pub(in crate::mosaic) matches: usize,
    pub(in crate::mosaic) weighted_support: f64,
    pub(in crate::mosaic) mean_centroid_error: f64,
    pub(in crate::mosaic) mean_anchor_error: f64,
    pub(in crate::mosaic) mean_relative_error: f64,
    pub(in crate::mosaic) mean_orientation_error_degrees: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct ContactBlobMatch {
    first: usize,
    second: usize,
    centroid_error: f64,
    score: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct ContactBlobRefinementDecision {
    refinement: super::RidgeAngleRefinement,
    accepted: bool,
    refined_support: ContactBlobSupportSummary,
    reason: &'static str,
}

pub(in crate::mosaic) fn apply_contact_blob_promotion(
    patches: &[MosaicPatch],
    edges: &mut [MosaicEdge],
    audit: &mut [ContactBlobPromotionAudit],
) {
    for (edge, audit) in edges.iter_mut().zip(audit.iter_mut()) {
        if !contact_blob_corroboration_candidate(edge) {
            continue;
        }
        let support = contact_blob_support_summary(patches, edge.a, edge.b, edge.transform_ab);
        if contact_blob_support_promotable(&support) {
            audit.promoted = true;
            audit.support_matches_before = support.matches;
            audit.weighted_support_before = support.weighted_support;
            audit.refinement_attempted = true;
            let refinement_decision = contact_blob_refinement(patches, edge);
            audit.refinement_rejection_reason = refinement_decision.reason.to_owned();
            audit.refined_support_matches = refinement_decision.refined_support.matches;
            audit.refined_weighted_support = refinement_decision.refined_support.weighted_support;
            audit.refined_mean_anchor_error = refinement_decision.refined_support.mean_anchor_error;
            audit.refined_mean_relative_error =
                refinement_decision.refined_support.mean_relative_error;
            audit.refined_mean_orientation_error_degrees = f64::NAN;
            let refinement = refinement_decision.refinement;
            audit.ridge_samples = refinement.samples;
            audit.ridge_weight = refinement.weight;
            audit.raw_correction_degrees = refinement.raw_correction.to_degrees();
            audit.applied_correction_degrees = refinement.applied_correction.to_degrees();
            audit.rms_before_degrees = refinement.rms_before.to_degrees();
            audit.rms_after_degrees = refinement.rms_after.to_degrees();
            if refinement_decision.accepted {
                edge.transform_ab = refinement.refined_transform;
                audit.angle_refined = true;
                audit.support_matches_after = refinement_decision.refined_support.matches;
                audit.weighted_support_after = refinement_decision.refined_support.weighted_support;
            } else {
                audit.support_matches_after = support.matches;
                audit.weighted_support_after = support.weighted_support;
            }
            edge.accepted = true;
            edge.provisional = true;
            edge.promotion_support = support.matches;
        }
    }
}

pub(in crate::mosaic) fn contact_blob_support_summary(
    patches: &[MosaicPatch],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
) -> ContactBlobSupportSummary {
    let first_blobs = contact_blobs_for_patch(&patches[first]);
    let second_blobs = contact_blobs_for_patch(&patches[second]);
    summarize_contact_blob_matches(&contact_blob_matches(
        &first_blobs,
        &second_blobs,
        transform,
    ))
}

pub(in crate::mosaic) fn contact_blob_support_promotable(
    summary: &ContactBlobSupportSummary,
) -> bool {
    summary.matches >= 3
        && summary.weighted_support >= 1.20
        && summary.mean_centroid_error.is_finite()
        && summary.mean_centroid_error <= 2.50
}

fn contact_blob_corroboration_candidate(edge: &MosaicEdge) -> bool {
    edge.evidence_kind == EdgeEvidenceKind::DescriptorOnly
        && !edge.accepted
        && edge.inliers >= CONTACT_BLOB_PROMOTE_MIN_INLIERS
        && edge.average_hamming <= CONTACT_BLOB_PROMOTE_MAX_HAMMING
        && edge.residual_rms <= CONTACT_BLOB_PROMOTE_MAX_RESIDUAL
        && edge.orientation_rms_degrees <= CONTACT_BLOB_PROMOTE_MAX_ORIENTATION_RMS_DEGREES
        && edge.inlier_spread >= CONTACT_BLOB_PROMOTE_MIN_SPREAD
        && edge.geometry_score >= CONTACT_BLOB_PROMOTE_MIN_GEOMETRY
        && edge.pair_distance_rms <= CONTACT_BLOB_PROMOTE_MAX_PAIR_DISTANCE_RMS
}

fn contact_blob_refinement(
    patches: &[MosaicPatch],
    edge: &MosaicEdge,
) -> ContactBlobRefinementDecision {
    let refinement = ridge_angle_refinement(patches, edge.a, edge.b, edge.transform_ab);
    if refinement.samples == 0 {
        return contact_blob_refinement_rejected(refinement, "no_ridge_samples");
    }
    let rms_before = refinement.rms_before.to_degrees();
    let rms_after = refinement.rms_after.to_degrees();
    if !rms_before.is_finite() || !rms_after.is_finite() {
        return contact_blob_refinement_rejected(refinement, "ridge_rms_not_finite");
    }
    if rms_before < CONTACT_BLOB_REFINE_MIN_RIDGE_RMS_DEGREES {
        return contact_blob_refinement_rejected(refinement, "ridge_rms_below_min");
    }
    if rms_before - rms_after < CONTACT_BLOB_REFINE_MIN_RIDGE_RMS_IMPROVEMENT_DEGREES {
        return contact_blob_refinement_rejected(refinement, "ridge_improvement_below_min");
    }
    let refined_support =
        contact_blob_support_summary(patches, edge.a, edge.b, refinement.refined_transform);
    if refined_support.matches < CONTACT_BLOB_REFINE_MIN_MATCHES {
        return contact_blob_refinement_rejected_with_support(
            refinement,
            "refined_match_below_min",
            refined_support,
        );
    }
    if !refined_support.weighted_support.is_finite()
        || refined_support.weighted_support < CONTACT_BLOB_REFINE_MIN_WEIGHTED_SUPPORT
    {
        return contact_blob_refinement_rejected_with_support(
            refinement,
            "refined_support_below_min",
            refined_support,
        );
    }
    if !refined_support.mean_centroid_error.is_finite()
        || refined_support.mean_centroid_error > 2.50
    {
        return contact_blob_refinement_rejected_with_support(
            refinement,
            "refined_centroid_error_above_limit",
            refined_support,
        );
    }
    ContactBlobRefinementDecision {
        refinement,
        accepted: true,
        refined_support,
        reason: "accepted",
    }
}

fn contact_blob_refinement_rejected(
    refinement: super::RidgeAngleRefinement,
    reason: &'static str,
) -> ContactBlobRefinementDecision {
    contact_blob_refinement_rejected_with_support(
        refinement,
        reason,
        ContactBlobSupportSummary::default(),
    )
}

fn contact_blob_refinement_rejected_with_support(
    refinement: super::RidgeAngleRefinement,
    reason: &'static str,
    refined_support: ContactBlobSupportSummary,
) -> ContactBlobRefinementDecision {
    ContactBlobRefinementDecision {
        refinement,
        accepted: false,
        refined_support,
        reason,
    }
}

fn contact_blobs_for_patch(patch: &MosaicPatch) -> Vec<ContactBlob> {
    let mut sorted = patch.raw.image.pixels().to_vec();
    sorted.sort_unstable();
    CONTACT_MASKS
        .into_iter()
        .flat_map(|mask| contact_blobs_for_mask(patch, mask, &sorted))
        .collect()
}

fn contact_blobs_for_mask(
    patch: &MosaicPatch,
    mask: ContactMaskSpec,
    sorted: &[u8],
) -> Vec<ContactBlob> {
    let threshold = percentile_nearest_rank(sorted, mask.threshold_percentile());
    let width = patch.raw.image.width();
    let height = patch.raw.image.height();
    let selected = patch
        .raw
        .image
        .pixels()
        .iter()
        .map(|value| mask.selects(*value, threshold))
        .collect::<Vec<_>>();
    let mut visited = vec![false; selected.len()];
    let mut components = Vec::new();
    for index in 0..selected.len() {
        if visited[index] || !selected[index] {
            continue;
        }
        let component = flood_component(index, width, height, &selected, &mut visited);
        if component.len() < CONTACT_BLOB_MIN_AREA {
            continue;
        }
        components.push(component);
    }
    components.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| left.first().cmp(&right.first()))
    });
    components
        .iter()
        .take(CONTACT_BLOB_MAX_PER_MASK)
        .map(|component| describe_component(patch, mask, component))
        .collect()
}

fn describe_component(
    patch: &MosaicPatch,
    mask: ContactMaskSpec,
    component: &[usize],
) -> ContactBlob {
    let width = patch.raw.image.width();
    let (sum_x, sum_y) = component.iter().fold((0.0, 0.0), |(sum_x, sum_y), index| {
        (
            sum_x + (index % width) as f64,
            sum_y + (index / width) as f64,
        )
    });
    let centroid_x = sum_x / component.len() as f64;
    let centroid_y = sum_y / component.len() as f64;
    ContactBlob {
        mask,
        centroid_x,
        centroid_y,
    }
}

fn flood_component(
    start: usize,
    width: usize,
    height: usize,
    selected: &[bool],
    visited: &mut [bool],
) -> Vec<usize> {
    let mut queue = VecDeque::from([start]);
    visited[start] = true;
    let mut component = Vec::new();
    while let Some(index) = queue.pop_front() {
        component.push(index);
        let x = index % width;
        let y = index / width;
        for dy in -1_isize..=1 {
            for dx in -1_isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                    continue;
                }
                let neighbor = ny as usize * width + nx as usize;
                if !visited[neighbor] && selected[neighbor] {
                    visited[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    component
}

fn contact_blob_matches(
    first_blobs: &[ContactBlob],
    second_blobs: &[ContactBlob],
    transform: SimilarityTransform,
) -> Vec<ContactBlobMatch> {
    let mut candidates = Vec::new();
    for (first_index, first) in first_blobs.iter().enumerate() {
        let (predicted_x, predicted_y) =
            transform.transform_point(first.centroid_x, first.centroid_y);
        for (second_index, second) in second_blobs.iter().enumerate() {
            if first.mask != second.mask {
                continue;
            }
            let centroid_error =
                (predicted_x - second.centroid_x).hypot(predicted_y - second.centroid_y);
            let score = contact_blob_match_score(centroid_error);
            candidates.push(ContactBlobMatch {
                first: first_index,
                second: second_index,
                centroid_error,
                score,
            });
        }
    }
    candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut used_first = vec![false; first_blobs.len()];
    let mut used_second = vec![false; second_blobs.len()];
    let mut matches = Vec::new();
    for candidate in candidates {
        if !contact_blob_match_is_stable(&candidate)
            || used_first[candidate.first]
            || used_second[candidate.second]
        {
            continue;
        }
        used_first[candidate.first] = true;
        used_second[candidate.second] = true;
        matches.push(candidate);
    }
    matches
}

fn contact_blob_match_is_stable(candidate: &ContactBlobMatch) -> bool {
    candidate.centroid_error <= CONTACT_BLOB_STABLE_MAX_CENTROID_ERROR
}

fn contact_blob_match_score(centroid_error: f64) -> f64 {
    (1.0 - centroid_error / CONTACT_BLOB_STABLE_MAX_CENTROID_ERROR).clamp(0.0, 1.0)
}

fn summarize_contact_blob_matches(matches: &[ContactBlobMatch]) -> ContactBlobSupportSummary {
    ContactBlobSupportSummary {
        matches: matches.len(),
        weighted_support: matches.iter().map(|matched| matched.score).sum(),
        mean_centroid_error: mean(matches.iter().map(|matched| matched.centroid_error)),
        mean_anchor_error: f64::NAN,
        mean_relative_error: f64::NAN,
        mean_orientation_error_degrees: f64::NAN,
    }
}

fn percentile_nearest_rank(sorted: &[u8], percentile: f64) -> u8 {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0;
    let mut count = 0;
    for value in values {
        total += value;
        count += 1;
    }
    if count == 0 {
        f64::NAN
    } else {
        total / count as f64
    }
}
