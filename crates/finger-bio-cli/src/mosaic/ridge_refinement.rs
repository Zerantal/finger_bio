use finger_bio_core::{MosaicEdge, SimilarityTransform, axial_angle_delta};

use super::{ContactBlobPromotionAudit, MosaicPatch};

const RIDGE_REFINEMENT_STRIDE: usize = 3;
const RIDGE_REFINEMENT_MIN_COHERENCE: f64 = 0.08;
const RIDGE_REFINEMENT_MAX_CORRECTION_DEGREES: f64 = 3.0;
const ACCEPTED_EDGE_REFINE_MIN_RIDGE_RMS_DEGREES: f64 = 5.0;
const ACCEPTED_EDGE_REFINE_MIN_RIDGE_RMS_IMPROVEMENT_DEGREES: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::mosaic) struct RidgeAngleRefinement {
    pub(in crate::mosaic) samples: usize,
    pub(in crate::mosaic) weight: f64,
    pub(in crate::mosaic) raw_correction: f64,
    pub(in crate::mosaic) applied_correction: f64,
    pub(in crate::mosaic) rms_before: f64,
    pub(in crate::mosaic) rms_after: f64,
    pub(in crate::mosaic) refined_transform: SimilarityTransform,
}

pub(in crate::mosaic) fn ridge_angle_refinement(
    patches: &[MosaicPatch],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
) -> RidgeAngleRefinement {
    let first_patch = &patches[first];
    let second_patch = &patches[second];
    let width = first_patch.raw.image.width();
    let height = first_patch.raw.image.height();
    let second_width = second_patch.raw.image.width();
    let second_height = second_patch.raw.image.height();
    let mut samples = Vec::new();
    let mut sine = 0.0;
    let mut cosine = 0.0;
    for y in (0..height).step_by(RIDGE_REFINEMENT_STRIDE) {
        for x in (0..width).step_by(RIDGE_REFINEMENT_STRIDE) {
            let first_index = y * width + x;
            let first_coherence = first_patch.topology_coherence[first_index];
            if first_coherence < RIDGE_REFINEMENT_MIN_COHERENCE {
                continue;
            }
            if first_patch.topology_binary.pixels()[first_index] == 0 {
                continue;
            }
            let (mapped_x, mapped_y) = transform.transform_point(x as f64, y as f64);
            let second_x = mapped_x.round() as isize;
            let second_y = mapped_y.round() as isize;
            if second_x < 0
                || second_y < 0
                || second_x >= second_width as isize
                || second_y >= second_height as isize
            {
                continue;
            }
            let second_index = second_y as usize * second_width + second_x as usize;
            let second_coherence = second_patch.topology_coherence[second_index];
            if second_coherence < RIDGE_REFINEMENT_MIN_COHERENCE {
                continue;
            }
            if second_patch.topology_binary.pixels()[second_index] == 0 {
                continue;
            }
            let weight = (first_coherence * second_coherence).sqrt();
            let delta = (second_patch.topology_orientation[second_index]
                - first_patch.topology_orientation[first_index]
                - transform.angle)
                .rem_euclid(std::f64::consts::PI);
            sine += weight * (2.0 * delta).sin();
            cosine += weight * (2.0 * delta).cos();
            samples.push(OrientationSample { delta, weight });
        }
    }

    let raw_correction = if samples.is_empty() {
        0.0
    } else {
        0.5 * sine.atan2(cosine)
    };
    let max_correction = RIDGE_REFINEMENT_MAX_CORRECTION_DEGREES.to_radians();
    let applied_correction = raw_correction.clamp(-max_correction, max_correction);
    let rms_before = orientation_rms(samples.iter().map(|sample| (sample.delta, sample.weight)));
    let rms_after = orientation_rms(
        samples
            .iter()
            .map(|sample| (sample.delta - applied_correction, sample.weight)),
    );
    RidgeAngleRefinement {
        samples: samples.len(),
        weight: samples.iter().map(|sample| sample.weight).sum(),
        raw_correction,
        applied_correction,
        rms_before,
        rms_after,
        refined_transform: apply_centered_angle_correction(
            transform,
            width,
            height,
            applied_correction,
        ),
    }
}

pub(in crate::mosaic) fn apply_accepted_edge_ridge_refinement(
    patches: &[MosaicPatch],
    edges: &mut [MosaicEdge],
    contact_audit: &[ContactBlobPromotionAudit],
) {
    for (edge, audit) in edges.iter_mut().zip(contact_audit) {
        let promoted_or_provisional =
            edge.topology_anchor_confirmed || edge.promotion_support > 0 || edge.provisional;
        if !edge.accepted || edge.base_accepted || audit.angle_refined || !promoted_or_provisional {
            continue;
        }
        let refinement = ridge_angle_refinement(patches, edge.a, edge.b, edge.transform_ab);
        if accepted_edge_refinement_worth_applying(refinement) {
            edge.transform_ab = refinement.refined_transform;
        }
    }
}

fn accepted_edge_refinement_worth_applying(refinement: RidgeAngleRefinement) -> bool {
    if refinement.samples == 0 {
        return false;
    }
    let rms_before = refinement.rms_before.to_degrees();
    let rms_after = refinement.rms_after.to_degrees();
    rms_before.is_finite()
        && rms_after.is_finite()
        && rms_before >= ACCEPTED_EDGE_REFINE_MIN_RIDGE_RMS_DEGREES
        && rms_before - rms_after >= ACCEPTED_EDGE_REFINE_MIN_RIDGE_RMS_IMPROVEMENT_DEGREES
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct OrientationSample {
    delta: f64,
    weight: f64,
}

fn orientation_rms(samples: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut weighted_error = 0.0;
    let mut total_weight = 0.0;
    for (delta, weight) in samples {
        let error = axial_angle_delta(delta, 0.0);
        weighted_error += error * error * weight;
        total_weight += weight;
    }
    if total_weight <= 0.0 {
        f64::NAN
    } else {
        (weighted_error / total_weight).sqrt()
    }
}

fn apply_centered_angle_correction(
    transform: SimilarityTransform,
    width: usize,
    height: usize,
    correction: f64,
) -> SimilarityTransform {
    let center_x = (width as f64 - 1.0) * 0.5;
    let center_y = (height as f64 - 1.0) * 0.5;
    let (mapped_center_x, mapped_center_y) = transform.transform_point(center_x, center_y);
    let angle = transform.angle + correction;
    let cos = angle.cos();
    let sin = angle.sin();
    SimilarityTransform {
        angle,
        tx: mapped_center_x - (center_x * cos - center_y * sin),
        ty: mapped_center_y - (center_x * sin + center_y * cos),
    }
}
