use crate::{GrayImage, ImageDimensions};

use super::{PreprocessError, ScalarField};

/// Invert grayscale intensity.
#[must_use]
pub fn invert(image: &GrayImage) -> GrayImage {
    image_from_pixels(
        image.dimensions(),
        image.pixels().iter().map(|value| 255 - value).collect(),
    )
}

/// Robustly stretch grayscale contrast between two percentiles.
///
/// # Errors
///
/// Returns [`PreprocessError::InvalidPercentiles`] for non-finite, reversed, or
/// out-of-range percentile values.
pub fn contrast_stretch(
    image: &GrayImage,
    low_percentile: f64,
    high_percentile: f64,
) -> Result<GrayImage, PreprocessError> {
    validate_percentiles(low_percentile, high_percentile)?;
    Ok(stretch_validated(image, low_percentile, high_percentile))
}

/// Compute the local mean in a square window clipped at image boundaries.
#[must_use]
pub fn mean_filter(image: &GrayImage, radius: usize) -> ScalarField {
    let dimensions = image.dimensions();
    let mut means = Vec::with_capacity(image.pixels().len());
    for y in 0..dimensions.height {
        let y_start = y.saturating_sub(radius);
        let y_end = y.saturating_add(radius).min(dimensions.height - 1);
        for x in 0..dimensions.width {
            let x_start = x.saturating_sub(radius);
            let x_end = x.saturating_add(radius).min(dimensions.width - 1);
            let mut total = 0_u64;
            let mut count = 0_usize;
            for yy in y_start..=y_end {
                let row = yy * dimensions.width;
                for xx in x_start..=x_end {
                    total += u64::from(image.pixels()[row + xx]);
                    count += 1;
                }
            }
            means.push(total as f64 / count as f64);
        }
    }
    ScalarField {
        dimensions,
        values: means,
    }
}

/// Subtract a local mean and robustly stretch the result.
#[must_use]
pub fn local_normalize(image: &GrayImage, radius: usize) -> GrayImage {
    let means = mean_filter(image, radius);
    let centered = image_from_pixels(
        image.dimensions(),
        image
            .pixels()
            .iter()
            .zip(means.values())
            .map(|(value, mean)| clamp_u8(f64::from(*value) - mean + 128.0))
            .collect(),
    );
    stretch_validated(&centered, 1.0, 99.0)
}

/// Standardize each pixel using local mean and variance, then stretch contrast.
#[must_use]
pub fn local_standardize(image: &GrayImage, radius: usize, target_stddev: f64) -> GrayImage {
    let (means, stddevs) = local_stats(image, radius);
    let standardized = image_from_pixels(
        image.dimensions(),
        image
            .pixels()
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let stddev = stddevs[index].max(8.0);
                clamp_u8(128.0 + (f64::from(*value) - means[index]) * target_stddev / stddev)
            })
            .collect(),
    );
    stretch_validated(&standardized, 1.0, 99.0)
}

/// Apply the Python reference defaults: radius 7 and target standard deviation 48.
#[must_use]
pub fn local_standardize_default(image: &GrayImage) -> GrayImage {
    local_standardize(image, 7, 48.0)
}

/// Blend pixels toward neutral gray according to a unit confidence field.
///
/// # Panics
///
/// Panics when the confidence field dimensions differ from the image.
#[must_use]
pub fn apply_confidence(image: &GrayImage, confidence: &ScalarField) -> GrayImage {
    assert_eq!(image.dimensions(), confidence.dimensions());
    image_from_pixels(
        image.dimensions(),
        image
            .pixels()
            .iter()
            .zip(confidence.values())
            .map(|(pixel, weight)| {
                clamp_u8(128.0 + (f64::from(*pixel) - 128.0) * weight.clamp(0.0, 1.0))
            })
            .collect(),
    )
}

/// Sharpen an image by subtracting a local mean.
#[must_use]
pub fn unsharp(image: &GrayImage, radius: usize, amount: f64) -> GrayImage {
    let blur = mean_filter(image, radius);
    image_from_pixels(
        image.dimensions(),
        image
            .pixels()
            .iter()
            .zip(blur.values())
            .map(|(value, mean)| {
                let value = f64::from(*value);
                clamp_u8(value + amount * (value - mean))
            })
            .collect(),
    )
}

/// High-pass filter followed by robust contrast stretching.
#[must_use]
pub fn highpass(image: &GrayImage, radius: usize) -> GrayImage {
    let blur = mean_filter(image, radius);
    let filtered = image_from_pixels(
        image.dimensions(),
        image
            .pixels()
            .iter()
            .zip(blur.values())
            .map(|(value, mean)| clamp_u8(128.0 + f64::from(*value) - mean))
            .collect(),
    );
    stretch_validated(&filtered, 1.0, 99.0)
}

pub(super) fn local_stats(image: &GrayImage, radius: usize) -> (Vec<f64>, Vec<f64>) {
    let dimensions = image.dimensions();
    let mut means = Vec::with_capacity(image.pixels().len());
    let mut stddevs = Vec::with_capacity(image.pixels().len());
    for y in 0..dimensions.height {
        let y_start = y.saturating_sub(radius);
        let y_end = y.saturating_add(radius).min(dimensions.height - 1);
        for x in 0..dimensions.width {
            let x_start = x.saturating_sub(radius);
            let x_end = x.saturating_add(radius).min(dimensions.width - 1);
            let mut total = 0.0;
            let mut square_total = 0.0;
            let mut count = 0_usize;
            for yy in y_start..=y_end {
                let row = yy * dimensions.width;
                for xx in x_start..=x_end {
                    let value = f64::from(image.pixels()[row + xx]);
                    total += value;
                    square_total += value * value;
                    count += 1;
                }
            }
            let mean = total / count as f64;
            let variance = (square_total / count as f64 - mean * mean).max(0.0);
            means.push(mean);
            stddevs.push(variance.sqrt());
        }
    }
    (means, stddevs)
}

pub(super) fn smooth_field(dimensions: ImageDimensions, values: &[f64], radius: usize) -> Vec<f64> {
    let mut smoothed = Vec::with_capacity(values.len());
    for y in 0..dimensions.height {
        let y_start = y.saturating_sub(radius);
        let y_end = y.saturating_add(radius).min(dimensions.height - 1);
        for x in 0..dimensions.width {
            let x_start = x.saturating_sub(radius);
            let x_end = x.saturating_add(radius).min(dimensions.width - 1);
            let mut total = 0.0;
            let mut count = 0_usize;
            for yy in y_start..=y_end {
                let row = yy * dimensions.width;
                for xx in x_start..=x_end {
                    total += values[row + xx];
                    count += 1;
                }
            }
            smoothed.push(total / count as f64);
        }
    }
    smoothed
}

pub(super) fn stretch_validated(
    image: &GrayImage,
    low_percentile: f64,
    high_percentile: f64,
) -> GrayImage {
    let low = percentile(image.pixels(), low_percentile);
    let high = percentile(image.pixels(), high_percentile);
    if high <= low {
        return image.clone();
    }
    let span = f64::from(high - low);
    image_from_pixels(
        image.dimensions(),
        image
            .pixels()
            .iter()
            .map(|value| clamp_u8((f64::from(*value) - f64::from(low)) * 255.0 / span))
            .collect(),
    )
}

fn percentile(values: &[u8], percentile: f64) -> u8 {
    let mut ordered = values.to_vec();
    ordered.sort_unstable();
    let raw_index = (ordered.len() - 1) as f64 * percentile / 100.0;
    let index = raw_index.round_ties_even() as usize;
    ordered[index.min(ordered.len() - 1)]
}

fn validate_percentiles(low: f64, high: f64) -> Result<(), PreprocessError> {
    if low.is_finite()
        && high.is_finite()
        && (0.0..=100.0).contains(&low)
        && (0.0..=100.0).contains(&high)
        && low <= high
    {
        Ok(())
    } else {
        Err(PreprocessError::InvalidPercentiles)
    }
}

pub(super) fn clamp_u8(value: f64) -> u8 {
    if !value.is_finite() || value <= 0.0 {
        0
    } else if value >= 255.0 {
        255
    } else {
        (value + 0.5) as u8
    }
}

pub(super) fn image_from_pixels(dimensions: ImageDimensions, pixels: Vec<u8>) -> GrayImage {
    GrayImage::from_validated_pixels(dimensions, pixels)
}
