use std::collections::VecDeque;

use crate::{GrayImage, ImageDimensions};

use super::{
    ScalarField,
    filters::{local_stats, smooth_field},
    gabor::orientation_and_coherence_default,
    local_standardize_default,
};

/// Estimate soft fingerprint foreground confidence from original-image texture.
///
/// Local standard deviation below `low_stddev` maps to zero and values above
/// `high_stddev` map to one. The confidence field is then box-smoothed.
#[must_use]
pub fn foreground_confidence(
    image: &GrayImage,
    radius: usize,
    low_stddev: f64,
    high_stddev: f64,
    smooth_radius: usize,
) -> ScalarField {
    let (_, stddevs) = local_stats(image, radius);
    let span = (high_stddev - low_stddev).max(f64::EPSILON);
    let confidence: Vec<_> = stddevs
        .iter()
        .map(|stddev| ((stddev - low_stddev) / span).clamp(0.0, 1.0))
        .collect();
    ScalarField {
        dimensions: image.dimensions(),
        values: smooth_field(image.dimensions(), &confidence, smooth_radius),
    }
}

/// Refine contrast-based foreground confidence with fingerprint ridge periodicity.
///
/// A fingerprint produces alternating correlation at half a ridge wavelength and
/// positive correlation at a full wavelength. Isolated edges and broad smudges
/// can have high local contrast, but do not normally exhibit that pattern. Weak
/// pixels are retained only when connected to a strong ridge seed, after which a
/// small erosion keeps descriptor centres away from the foreground boundary.
#[must_use]
pub fn ridge_foreground_confidence(
    image: &GrayImage,
    radius: usize,
    low_stddev: f64,
    high_stddev: f64,
    smooth_radius: usize,
    erosion_radius: usize,
) -> ScalarField {
    let dimensions = image.dimensions();
    let contrast = foreground_confidence(image, radius, low_stddev, high_stddev, 0);
    let standardized = local_standardize_default(image);
    let orientation = orientation_and_coherence_default(&standardized);
    let periodicity: Vec<_> = (0..dimensions.height)
        .flat_map(|y| {
            let standardized = &standardized;
            let orientation = &orientation;
            (0..dimensions.width).map(move |x| {
                ridge_periodicity(
                    standardized,
                    x,
                    y,
                    orientation.orientations[y * dimensions.width + x],
                )
            })
        })
        .collect();
    let periodicity = smooth_field(dimensions, &periodicity, 3);
    let combined: Vec<_> = contrast
        .values()
        .iter()
        .zip(&periodicity)
        .map(|(contrast, periodicity)| contrast * periodicity)
        .collect();
    let connected = seeded_foreground(dimensions, &combined, 0.06, 0.30);
    let eroded = erode_mask(dimensions, &connected, erosion_radius);
    let connected_confidence: Vec<_> = combined
        .iter()
        .zip(&connected)
        .map(|(confidence, keep)| if *keep { *confidence } else { 0.0 })
        .collect();
    let smoothed = smooth_field(dimensions, &connected_confidence, smooth_radius);
    ScalarField {
        dimensions,
        values: smoothed
            .into_iter()
            .zip(eroded)
            .map(|(confidence, keep)| if keep { confidence } else { 0.0 })
            .collect(),
    }
}

fn ridge_periodicity(image: &GrayImage, x: usize, y: usize, ridge_angle: f64) -> f64 {
    const HALF_WAVELENGTH: usize = 4;
    const WAVELENGTH: usize = 8;
    const EXTENT: isize = 12;
    let normal_x = -ridge_angle.sin();
    let normal_y = ridge_angle.cos();
    let ridge_x = ridge_angle.cos();
    let ridge_y = ridge_angle.sin();
    let mut score = 0.0;
    let mut tracks = 0;
    for track in [-3.0, 0.0, 3.0] {
        let values: Vec<_> = (-EXTENT..=EXTENT)
            .map(|offset| {
                sample_bilinear_clamped(
                    image,
                    x as f64 + normal_x * offset as f64 + ridge_x * track,
                    y as f64 + normal_y * offset as f64 + ridge_y * track,
                ) - 128.0
            })
            .collect();
        let half = sequence_correlation(&values, HALF_WAVELENGTH);
        let full = sequence_correlation(&values, WAVELENGTH);
        score += ((full - half) * 0.5).clamp(0.0, 1.0);
        tracks += 1;
    }
    let alternating = score / f64::from(tracks);
    ((alternating - 0.03) / 0.32).clamp(0.0, 1.0)
}

fn sequence_correlation(values: &[f64], lag: usize) -> f64 {
    let count = values.len().saturating_sub(lag);
    if count < 2 {
        return 0.0;
    }
    let first_mean = values[..count].iter().sum::<f64>() / count as f64;
    let second_mean = values[lag..].iter().sum::<f64>() / count as f64;
    let mut covariance = 0.0;
    let mut first_variance = 0.0;
    let mut second_variance = 0.0;
    for index in 0..count {
        let first = values[index] - first_mean;
        let second = values[index + lag] - second_mean;
        covariance += first * second;
        first_variance += first * first;
        second_variance += second * second;
    }
    let denominator = (first_variance * second_variance).sqrt();
    if denominator <= f64::EPSILON {
        0.0
    } else {
        covariance / denominator
    }
}

fn sample_bilinear_clamped(image: &GrayImage, x: f64, y: f64) -> f64 {
    let x = x.clamp(0.0, (image.width() - 1) as f64);
    let y = y.clamp(0.0, (image.height() - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fraction_x = x - x0 as f64;
    let fraction_y = y - y0 as f64;
    let top = f64::from(image.pixels()[y0 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(image.pixels()[y0 * image.width() + x1]) * fraction_x;
    let bottom = f64::from(image.pixels()[y1 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(image.pixels()[y1 * image.width() + x1]) * fraction_x;
    top * (1.0 - fraction_y) + bottom * fraction_y
}

fn seeded_foreground(
    dimensions: ImageDimensions,
    confidence: &[f64],
    weak_threshold: f64,
    strong_threshold: f64,
) -> Vec<bool> {
    let mut keep = vec![false; confidence.len()];
    let mut queue = VecDeque::new();
    for (index, value) in confidence.iter().enumerate() {
        if *value >= strong_threshold {
            keep[index] = true;
            queue.push_back(index);
        }
    }
    while let Some(index) = queue.pop_front() {
        let x = index % dimensions.width;
        let y = index / dimensions.width;
        for yy in y.saturating_sub(1)..=(y + 1).min(dimensions.height - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(dimensions.width - 1) {
                let neighbor = yy * dimensions.width + xx;
                if !keep[neighbor] && confidence[neighbor] >= weak_threshold {
                    keep[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    keep
}

fn erode_mask(dimensions: ImageDimensions, mask: &[bool], radius: usize) -> Vec<bool> {
    if radius == 0 {
        return mask.to_vec();
    }
    let mut eroded = vec![false; mask.len()];
    for y in radius..dimensions.height.saturating_sub(radius) {
        for x in radius..dimensions.width.saturating_sub(radius) {
            eroded[y * dimensions.width + x] = (y - radius..=y + radius)
                .all(|yy| (x - radius..=x + radius).all(|xx| mask[yy * dimensions.width + xx]));
        }
    }
    eroded
}
