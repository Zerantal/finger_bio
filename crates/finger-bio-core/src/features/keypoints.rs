use super::{FeatureConfig, PATCH_RADIUS, PATCH_SIDE};
use crate::GrayImage;
use crate::preprocess::sobel_gradients;

#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub(super) score: f64,
    pub(super) x: usize,
    pub(super) y: usize,
}

pub(super) fn sobel_magnitude(image: &GrayImage) -> Vec<f64> {
    let gradients = sobel_gradients(image);
    gradients
        .horizontal()
        .iter()
        .zip(gradients.vertical())
        .map(|(horizontal, vertical)| (horizontal * horizontal + vertical * vertical).sqrt())
        .collect()
}

pub(super) fn nonmax_keypoints(
    width: usize,
    height: usize,
    response: &[f64],
    coherence: &[f64],
    foreground: &[f64],
    config: FeatureConfig,
) -> Vec<Candidate> {
    let mut ordered: Vec<_> = response
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            !config.foreground.enabled
                || foreground[*index] >= config.foreground.min_center_confidence
        })
        .map(|(_, value)| *value)
        .collect();
    if ordered.is_empty() {
        return Vec::new();
    }
    ordered.sort_by(f64::total_cmp);
    let threshold_index =
        ((ordered.len() - 1) as f64 * config.min_response_percentile / 100.0) as usize;
    let threshold = ordered[threshold_index];
    let mut candidates = Vec::new();

    for y in config.border..height - config.border {
        for x in config.border..width - config.border {
            let index = y * width + x;
            let value = response[index];
            if value < threshold || coherence[index] < config.min_coherence {
                continue;
            }
            if config.foreground.enabled
                && (foreground[index] < config.foreground.min_center_confidence
                    || descriptor_foreground_support(foreground, width, x, y)
                        < config.foreground.min_descriptor_support)
            {
                continue;
            }
            let y_start = y.saturating_sub(config.nonmax_radius).max(config.border);
            let y_end = (y + config.nonmax_radius + 1).min(height - config.border);
            let x_start = x.saturating_sub(config.nonmax_radius).max(config.border);
            let x_end = (x + config.nonmax_radius + 1).min(width - config.border);
            let local_maximum = (y_start..y_end)
                .all(|yy| (x_start..x_end).all(|xx| response[yy * width + xx] <= value));
            if local_maximum {
                candidates.push(Candidate {
                    score: value * (0.5 + coherence[index]),
                    x,
                    y,
                });
            }
        }
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| right.x.cmp(&left.x))
            .then_with(|| right.y.cmp(&left.y))
    });
    let minimum_distance_squared = config.nonmax_radius * config.nonmax_radius;
    let mut selected: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        if selected.iter().all(|other| {
            let dx = candidate.x.abs_diff(other.x);
            let dy = candidate.y.abs_diff(other.y);
            dx * dx + dy * dy >= minimum_distance_squared
        }) {
            selected.push(candidate);
            if selected.len() >= config.max_features {
                break;
            }
        }
    }
    selected
}

fn descriptor_foreground_support(foreground: &[f64], width: usize, x: usize, y: usize) -> f64 {
    let mut total = 0.0;
    for yy in y - PATCH_RADIUS as usize..=y + PATCH_RADIUS as usize {
        let row = yy * width;
        for xx in x - PATCH_RADIUS as usize..=x + PATCH_RADIUS as usize {
            total += foreground[row + xx];
        }
    }
    total / (PATCH_SIDE * PATCH_SIDE) as f64
}
