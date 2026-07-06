use std::f64::consts::PI;

use super::skeleton::{
    binary_transition_count, neighbor_ring_at, skeletonize_binary, topology_branch_directions,
};
use super::{axial_angle_delta, directional_angle_error, wrap_angle};
use crate::{GrayImage, sample_bilinear_or};

pub(super) fn trace_ridges(
    gabor: &GrayImage,
    ridge_confidence: &[f64],
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
    hard_ridge: &[bool],
    ridge_threshold: u8,
) -> Vec<bool> {
    let width = gabor.width();
    let height = gabor.height();
    let darkness = absolute_ridge_strength(gabor, ridge_threshold);
    let mut seeds = Vec::new();
    for y in 2..height - 2 {
        for x in 2..width - 2 {
            let index = y * width + x;
            if !hard_ridge[index] {
                continue;
            }
            let contrast =
                ridge_center_contrast(gabor, ridge_orientation[index], x as f64, y as f64);
            let score = darkness[index] + contrast * 2.0 + ridge_coherence[index] * 10.0;
            if contrast < 3.0 {
                continue;
            }
            if ridge_seed_candidate(gabor, ridge_orientation[index], x, y) {
                seeds.push((score, x, y));
            }
        }
    }
    seeds.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    let mut mask = vec![false; width * height];
    for (_, x, y) in seeds {
        let index = y * width + x;
        if mask_near(&mask, width, height, x, y, 2) {
            continue;
        }
        mask[index] = true;
        trace_ridge_direction(
            &mut mask,
            gabor,
            ridge_confidence,
            ridge_orientation,
            ridge_coherence,
            hard_ridge,
            &darkness,
            x as f64,
            y as f64,
            1.0,
        );
        trace_ridge_direction(
            &mut mask,
            gabor,
            ridge_confidence,
            ridge_orientation,
            ridge_coherence,
            hard_ridge,
            &darkness,
            x as f64,
            y as f64,
            -1.0,
        );
    }
    mask
}

fn absolute_ridge_strength(gabor: &GrayImage, ridge_threshold: u8) -> Vec<f64> {
    let (background_sum, background_count) = gabor
        .pixels()
        .iter()
        .filter(|pixel| **pixel > ridge_threshold)
        .fold((0_u64, 0_u64), |(sum, count), pixel| {
            (sum + u64::from(*pixel), count + 1)
        });
    let background_level = if background_count == 0 {
        255.0
    } else {
        background_sum as f64 / background_count as f64
    };
    gabor
        .pixels()
        .iter()
        .map(|pixel| (background_level - f64::from(*pixel)).max(0.0))
        .collect()
}

fn ridge_seed_candidate(gabor: &GrayImage, angle: f64, x: usize, y: usize) -> bool {
    ridge_center_contrast(gabor, angle, x as f64, y as f64) >= 3.0
}

fn ridge_center_contrast(gabor: &GrayImage, angle: f64, x: f64, y: f64) -> f64 {
    let center = sample_bilinear_or(gabor, x, y, 128.0);
    let normal_dx = -angle.sin();
    let normal_dy = angle.cos();
    let left = sample_bilinear_or(gabor, x + normal_dx * 2.0, y + normal_dy * 2.0, 128.0);
    let right = sample_bilinear_or(gabor, x - normal_dx * 2.0, y - normal_dy * 2.0, 128.0);
    (0.5 * (left + right) - center).max(0.0)
}

fn mask_near(
    mask: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    radius: usize,
) -> bool {
    for sample_y in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
        for sample_x in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
            if mask[sample_y * width + sample_x] {
                return true;
            }
        }
    }
    false
}

fn nearby_other_mask_pixel(
    mask: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    ignored_x: usize,
    ignored_y: usize,
) -> Option<(usize, usize)> {
    for sample_y in y.saturating_sub(1)..=(y + 1).min(height - 1) {
        for sample_x in x.saturating_sub(1)..=(x + 1).min(width - 1) {
            if sample_x == ignored_x && sample_y == ignored_y {
                continue;
            }
            if mask[sample_y * width + sample_x] {
                return Some((sample_x, sample_y));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn trace_ridge_direction(
    mask: &mut [bool],
    gabor: &GrayImage,
    ridge_confidence: &[f64],
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
    hard_ridge: &[bool],
    darkness: &[f64],
    start_x: f64,
    start_y: f64,
    sign: f64,
) {
    const STEP: f64 = 1.0;
    const MAX_STEPS: usize = 48;
    let width = gabor.width();
    let height = gabor.height();
    let mut current_x = start_x;
    let mut current_y = start_y;
    let mut current_angle = ridge_orientation[start_y as usize * width + start_x as usize];
    for _ in 0..MAX_STEPS {
        let predicted_x = current_x + current_angle.cos() * STEP * sign;
        let predicted_y = current_y + current_angle.sin() * STEP * sign;
        if predicted_x < 0.0
            || predicted_y < 0.0
            || predicted_x > (width - 1) as f64
            || predicted_y > (height - 1) as f64
        {
            break;
        }
        let normal_dx = -current_angle.sin();
        let normal_dy = current_angle.cos();
        let mut best = None;
        for offset in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            let candidate_x = predicted_x + normal_dx * offset;
            let candidate_y = predicted_y + normal_dy * offset;
            let candidate_ix = candidate_x.round().clamp(0.0, (width - 1) as f64) as usize;
            let candidate_iy = candidate_y.round().clamp(0.0, (height - 1) as f64) as usize;
            let current_ix = current_x.round().clamp(0.0, (width - 1) as f64) as usize;
            let current_iy = current_y.round().clamp(0.0, (height - 1) as f64) as usize;
            if candidate_ix == current_ix && candidate_iy == current_iy {
                continue;
            }
            let index = candidate_iy * width + candidate_ix;
            let confidence = ridge_confidence[index];
            let coherence = ridge_coherence[index];
            let candidate_angle = align_axial_angle(ridge_orientation[index], current_angle);
            let angle_error = axial_angle_delta(candidate_angle, current_angle);
            let contrast = ridge_center_contrast(gabor, candidate_angle, candidate_x, candidate_y);
            let score = darkness[index] + contrast * 2.0 + confidence * 4.0 + coherence * 10.0
                - angle_error * 30.0;
            if best.is_none_or(|(_, _, _, _, current_score, _)| score > current_score) {
                best = Some((
                    candidate_x,
                    candidate_y,
                    candidate_angle,
                    index,
                    score,
                    contrast,
                ));
            }
        }
        let Some((candidate_x, candidate_y, candidate_angle, candidate_index, score, contrast)) =
            best
        else {
            break;
        };
        let strong = hard_ridge[candidate_index]
            && contrast >= 2.0
            && score >= 10.0
            && ridge_coherence[candidate_index] >= 0.03;
        if !strong {
            break;
        }
        let current_ix = current_x.round().clamp(0.0, (width - 1) as f64) as usize;
        let current_iy = current_y.round().clamp(0.0, (height - 1) as f64) as usize;
        if let Some((existing_x, existing_y)) = nearby_other_mask_pixel(
            mask,
            width,
            height,
            candidate_index % width,
            candidate_index / width,
            current_ix,
            current_iy,
        ) {
            let approach = (existing_y as f64 - current_y).atan2(existing_x as f64 - current_x);
            let existing_index = existing_y * width + existing_x;
            let tangent_error = axial_angle_delta(approach, current_angle);
            let orientation_error =
                axial_angle_delta(ridge_orientation[existing_index], current_angle);
            if tangent_error <= 30.0_f64.to_radians() && orientation_error <= 25.0_f64.to_radians()
            {
                fill_binary_line(
                    mask,
                    width,
                    height,
                    current_x,
                    current_y,
                    existing_x as f64,
                    existing_y as f64,
                );
            }
            break;
        }
        fill_binary_line(
            mask,
            width,
            height,
            current_x,
            current_y,
            candidate_x,
            candidate_y,
        );
        current_x = candidate_x;
        current_y = candidate_y;
        current_angle = candidate_angle;
    }
}

fn align_axial_angle(mut angle: f64, reference: f64) -> f64 {
    while angle - reference > PI / 2.0 {
        angle -= PI;
    }
    while reference - angle > PI / 2.0 {
        angle += PI;
    }
    angle
}

pub(super) fn bridge_ridge_gaps(
    binary: &mut [bool],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
) {
    const MIN_GAP_DISTANCE: f64 = 2.0;
    const MAX_GAP_DISTANCE: f64 = 7.0;
    const MAX_DIRECTION_ERROR: f64 = PI / 4.0;
    const MIN_LINE_CONFIDENCE: f64 = 0.15;
    let skeleton = skeletonize_binary(binary, width, height);
    let mut endings = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !skeleton[index] || ridge_confidence[index] < 0.2 {
                continue;
            }
            let neighbors = neighbor_ring_at(&skeleton, width, x, y);
            if binary_transition_count(&neighbors) != 1 {
                continue;
            }
            let Some(direction) = topology_branch_directions(&neighbors).first().copied() else {
                continue;
            };
            endings.push((x, y, direction));
        }
    }
    let mut bridges = Vec::new();
    let mut used = vec![false; endings.len()];
    for first in 0..endings.len() {
        if used[first] {
            continue;
        }
        let (ax, ay, adir) = endings[first];
        let opposite = wrap_angle(adir + PI);
        let mut best: Option<(usize, f64)> = None;
        for second in first + 1..endings.len() {
            if used[second] {
                continue;
            }
            let (bx, by, bdir) = endings[second];
            let dx = bx as f64 - ax as f64;
            let dy = by as f64 - ay as f64;
            let distance = dx.hypot(dy);
            if !(MIN_GAP_DISTANCE..=MAX_GAP_DISTANCE).contains(&distance) {
                continue;
            }
            let direction_ab = dy.atan2(dx);
            let first_error = directional_angle_error(opposite, direction_ab);
            let second_error =
                directional_angle_error(wrap_angle(bdir + PI), wrap_angle(direction_ab + PI));
            if first_error > MAX_DIRECTION_ERROR || second_error > MAX_DIRECTION_ERROR {
                continue;
            }
            let line_confidence = topology_line_confidence(
                ridge_confidence,
                width,
                height,
                ax as f64,
                ay as f64,
                bx as f64,
                by as f64,
            );
            if line_confidence < MIN_LINE_CONFIDENCE {
                continue;
            }
            let score = first_error + second_error - line_confidence;
            if best.is_none_or(|(_, current)| score < current) {
                best = Some((second, score));
            }
        }
        if let Some((second, _)) = best {
            used[first] = true;
            used[second] = true;
            bridges.push((first, second));
        }
    }
    for (first, second) in bridges {
        let (ax, ay, _) = endings[first];
        let (bx, by, _) = endings[second];
        fill_binary_line(
            binary, width, height, ax as f64, ay as f64, bx as f64, by as f64,
        );
    }
}

fn topology_line_confidence(
    confidence: &[f64],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> f64 {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    if steps == 0 {
        return 0.0;
    }
    (0..=steps)
        .map(|step| {
            let fraction = step as f64 / steps as f64;
            let x = (x0 + (x1 - x0) * fraction).round() as usize;
            let y = (y0 + (y1 - y0) * fraction).round() as usize;
            confidence[y.min(height - 1) * width + x.min(width - 1)]
        })
        .fold(1.0, f64::min)
}

fn fill_binary_line(
    binary: &mut [bool],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    for step in 0..=steps.max(1) {
        let fraction = step as f64 / steps.max(1) as f64;
        let x = (x0 + (x1 - x0) * fraction).round() as isize;
        let y = (y0 + (y1 - y0) * fraction).round() as isize;
        if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
            continue;
        }
        binary[y as usize * width + x as usize] = true;
    }
}
