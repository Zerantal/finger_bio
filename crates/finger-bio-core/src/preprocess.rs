//! Fingerprint image normalization, ridge orientation, coherence, and Gabor filtering.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::error::Error;
use std::f64::consts::PI;
use std::fmt;

use crate::{GrayImage, ImageDimensions};

/// A row-major scalar field associated with an image.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarField {
    dimensions: ImageDimensions,
    values: Vec<f64>,
}

impl ScalarField {
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions {
        self.dimensions
    }

    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    #[must_use]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }
}

/// Horizontal and vertical Sobel gradient fields.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientField {
    dimensions: ImageDimensions,
    horizontal: Vec<f64>,
    vertical: Vec<f64>,
}

impl GradientField {
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions {
        self.dimensions
    }

    #[must_use]
    pub fn horizontal(&self) -> &[f64] {
        &self.horizontal
    }

    #[must_use]
    pub fn vertical(&self) -> &[f64] {
        &self.vertical
    }
}

/// Axial ridge orientation in radians and structure-tensor coherence.
#[derive(Clone, Debug, PartialEq)]
pub struct OrientationField {
    dimensions: ImageDimensions,
    orientations: Vec<f64>,
    coherence: Vec<f64>,
}

impl OrientationField {
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions {
        self.dimensions
    }

    #[must_use]
    pub fn orientations(&self) -> &[f64] {
        &self.orientations
    }

    #[must_use]
    pub fn coherence(&self) -> &[f64] {
        &self.coherence
    }

    #[must_use]
    pub fn orientation_image(&self) -> GrayImage {
        image_from_pixels(
            self.dimensions,
            self.orientations
                .iter()
                .map(|angle| clamp_u8(angle * 255.0 / PI))
                .collect(),
        )
    }

    #[must_use]
    pub fn coherence_image(&self) -> GrayImage {
        image_from_pixels(
            self.dimensions,
            self.coherence
                .iter()
                .map(|value| clamp_u8(value * 255.0))
                .collect(),
        )
    }
}

/// A normalized, zero-mean Gabor convolution kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct GaborKernel {
    size: usize,
    values: Vec<f64>,
}

impl GaborKernel {
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Parameters used by the orientation-selecting Gabor bank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaborConfig {
    pub orientations: usize,
    pub wavelength: f64,
    pub sigma: f64,
    pub gamma: f64,
    pub response_scale: f64,
}

impl Default for GaborConfig {
    fn default() -> Self {
        Self {
            orientations: 8,
            wavelength: 8.0,
            sigma: 3.2,
            gamma: 0.55,
            response_scale: 3.0,
        }
    }
}

/// Invalid preprocessing configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PreprocessError {
    InvalidPercentiles,
    InvalidGaborConfig,
}

impl fmt::Display for PreprocessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPercentiles => {
                formatter.write_str("percentiles must be finite and satisfy 0 <= low <= high <= 100")
            }
            Self::InvalidGaborConfig => formatter.write_str(
                "Gabor configuration requires orientations > 0 and finite positive wavelength, sigma, gamma, and response scale",
            ),
        }
    }
}

impl Error for PreprocessError {}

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

/// Generate a Gabor kernel with the Python reference normalization.
///
/// # Errors
///
/// Returns [`PreprocessError::InvalidGaborConfig`] for non-finite or non-positive
/// wavelength, sigma, or gamma.
pub fn gabor_kernel(
    theta: f64,
    wavelength: f64,
    sigma: f64,
    gamma: f64,
) -> Result<GaborKernel, PreprocessError> {
    if !theta.is_finite()
        || !wavelength.is_finite()
        || !sigma.is_finite()
        || !gamma.is_finite()
        || wavelength <= 0.0
        || sigma <= 0.0
        || gamma <= 0.0
    {
        return Err(PreprocessError::InvalidGaborConfig);
    }

    let radius = (sigma * 2.5).ceil() as usize;
    let size = radius * 2 + 1;
    let mut values = Vec::with_capacity(size * size);
    let cos_theta = theta.cos();
    let sin_theta = theta.sin();
    let radius_signed = isize::try_from(radius).map_err(|_| PreprocessError::InvalidGaborConfig)?;
    let mut mean = 0.0;

    for y in -radius_signed..=radius_signed {
        for x in -radius_signed..=radius_signed {
            let x = x as f64;
            let y = y as f64;
            let rotated_x = x * cos_theta + y * sin_theta;
            let rotated_y = -x * sin_theta + y * cos_theta;
            let envelope = (-(rotated_x * rotated_x + gamma * gamma * rotated_y * rotated_y)
                / (2.0 * sigma * sigma))
                .exp();
            let value = envelope * (2.0 * PI * rotated_x / wavelength).cos();
            values.push(value);
            mean += value;
        }
    }

    mean /= values.len() as f64;
    for value in &mut values {
        *value -= mean;
    }
    let norm: f64 = values.iter().map(|value| value.abs()).sum();
    if norm > 0.0 {
        for value in &mut values {
            *value /= norm;
        }
    }
    Ok(GaborKernel { size, values })
}

/// Convolve an image using edge-clamped sampling.
#[must_use]
pub fn convolve(image: &GrayImage, kernel: &GaborKernel) -> ScalarField {
    let dimensions = image.dimensions();
    let radius = kernel.size / 2;
    let mut output = Vec::with_capacity(image.pixels().len());
    for y in 0..dimensions.height {
        for x in 0..dimensions.width {
            let mut total = 0.0;
            for kernel_y in 0..kernel.size {
                let source_y = (y + kernel_y)
                    .saturating_sub(radius)
                    .min(dimensions.height - 1);
                let source_row = source_y * dimensions.width;
                let kernel_row = kernel_y * kernel.size;
                for kernel_x in 0..kernel.size {
                    let source_x = (x + kernel_x)
                        .saturating_sub(radius)
                        .min(dimensions.width - 1);
                    total += f64::from(image.pixels()[source_row + source_x])
                        * kernel.values[kernel_row + kernel_x];
                }
            }
            output.push(total);
        }
    }
    ScalarField {
        dimensions,
        values: output,
    }
}

/// Compute horizontal and vertical Sobel gradients.
#[must_use]
pub fn sobel_gradients(image: &GrayImage) -> GradientField {
    let dimensions = image.dimensions();
    let count = image.pixels().len();
    let mut horizontal = vec![0.0; count];
    let mut vertical = vec![0.0; count];
    if dimensions.width < 3 || dimensions.height < 3 {
        return GradientField {
            dimensions,
            horizontal,
            vertical,
        };
    }

    let pixels = image.pixels();
    for y in 1..dimensions.height - 1 {
        for x in 1..dimensions.width - 1 {
            let index = y * dimensions.width + x;
            let top_left = f64::from(pixels[(y - 1) * dimensions.width + x - 1]);
            let top_center = f64::from(pixels[(y - 1) * dimensions.width + x]);
            let top_right = f64::from(pixels[(y - 1) * dimensions.width + x + 1]);
            let middle_left = f64::from(pixels[y * dimensions.width + x - 1]);
            let middle_right = f64::from(pixels[y * dimensions.width + x + 1]);
            let bottom_left = f64::from(pixels[(y + 1) * dimensions.width + x - 1]);
            let bottom_center = f64::from(pixels[(y + 1) * dimensions.width + x]);
            let bottom_right = f64::from(pixels[(y + 1) * dimensions.width + x + 1]);
            horizontal[index] = -top_left - 2.0 * middle_left - bottom_left
                + top_right
                + 2.0 * middle_right
                + bottom_right;
            vertical[index] = -top_left - 2.0 * top_center - top_right
                + bottom_left
                + 2.0 * bottom_center
                + bottom_right;
        }
    }
    GradientField {
        dimensions,
        horizontal,
        vertical,
    }
}

/// Estimate axial ridge orientation and structure-tensor coherence.
#[must_use]
pub fn orientation_and_coherence(image: &GrayImage, radius: usize) -> OrientationField {
    let dimensions = image.dimensions();
    let gradients = sobel_gradients(image);
    let mut orientations = vec![0.0; image.pixels().len()];
    let mut coherence = vec![0.0; image.pixels().len()];

    for y in 0..dimensions.height {
        let y_start = y.saturating_sub(radius);
        let y_end = y.saturating_add(radius).min(dimensions.height - 1);
        for x in 0..dimensions.width {
            let x_start = x.saturating_sub(radius);
            let x_end = x.saturating_add(radius).min(dimensions.width - 1);
            let mut horizontal_energy = 0.0;
            let mut vertical_energy = 0.0;
            let mut cross_energy = 0.0;
            for yy in y_start..=y_end {
                let row = yy * dimensions.width;
                for xx in x_start..=x_end {
                    let index = row + xx;
                    let gx = gradients.horizontal[index];
                    let gy = gradients.vertical[index];
                    horizontal_energy += gx * gx;
                    vertical_energy += gy * gy;
                    cross_energy += gx * gy;
                }
            }

            let gradient_theta =
                0.5 * (2.0 * cross_energy).atan2(horizontal_energy - vertical_energy);
            let ridge_theta = (gradient_theta + PI / 2.0).rem_euclid(PI);
            let denominator = horizontal_energy + vertical_energy;
            let coherence_value = if denominator > 0.0 {
                ((horizontal_energy - vertical_energy).powi(2) + 4.0 * cross_energy * cross_energy)
                    .sqrt()
                    / denominator
            } else {
                0.0
            };
            let index = y * dimensions.width + x;
            orientations[index] = ridge_theta;
            coherence[index] = coherence_value.clamp(0.0, 1.0);
        }
    }
    OrientationField {
        dimensions,
        orientations,
        coherence,
    }
}

/// Apply the Python reference orientation radius of 5.
#[must_use]
pub fn orientation_and_coherence_default(image: &GrayImage) -> OrientationField {
    orientation_and_coherence(image, 5)
}

/// Select the strongest absolute response from an oriented Gabor bank.
///
/// # Errors
///
/// Returns [`PreprocessError::InvalidGaborConfig`] when configuration values are
/// non-finite, non-positive, or contain zero orientations.
pub fn gabor_bank(image: &GrayImage, config: GaborConfig) -> Result<GrayImage, PreprocessError> {
    if config.orientations == 0
        || !config.response_scale.is_finite()
        || config.response_scale <= 0.0
    {
        return Err(PreprocessError::InvalidGaborConfig);
    }
    let source = local_standardize_default(image);
    let mut best = vec![0.0_f64; image.pixels().len()];
    for orientation in 0..config.orientations {
        let theta = PI * orientation as f64 / config.orientations as f64;
        let kernel = gabor_kernel(theta, config.wavelength, config.sigma, config.gamma)?;
        let response = convolve(&source, &kernel);
        for (best_value, response_value) in best.iter_mut().zip(response.values()) {
            if response_value.abs() > best_value.abs() {
                *best_value = *response_value;
            }
        }
    }
    let response = image_from_pixels(
        image.dimensions(),
        best.iter()
            .map(|value| clamp_u8(128.0 + value * config.response_scale))
            .collect(),
    );
    Ok(stretch_validated(&response, 1.0, 99.0))
}

/// Apply the Python reference eight-orientation Gabor configuration.
///
/// # Errors
///
/// Returns an error only if the built-in configuration is invalid.
pub fn gabor_bank_default(image: &GrayImage) -> Result<GrayImage, PreprocessError> {
    gabor_bank(image, GaborConfig::default())
}

fn local_stats(image: &GrayImage, radius: usize) -> (Vec<f64>, Vec<f64>) {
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

fn stretch_validated(image: &GrayImage, low_percentile: f64, high_percentile: f64) -> GrayImage {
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

fn clamp_u8(value: f64) -> u8 {
    if !value.is_finite() || value <= 0.0 {
        0
    } else if value >= 255.0 {
        255
    } else {
        (value + 0.5) as u8
    }
}

fn image_from_pixels(dimensions: ImageDimensions, pixels: Vec<u8>) -> GrayImage {
    GrayImage::from_validated_pixels(dimensions, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn procedural_image() -> GrayImage {
        let dimensions = ImageDimensions {
            width: 64,
            height: 80,
        };
        let pixels = (0..dimensions.height)
            .flat_map(|y| {
                (0..dimensions.width)
                    .map(move |x| ((x * 31 + y * 17 + x * y * 3 + (x * x + y * y) * 5) % 256) as u8)
            })
            .collect();
        GrayImage::new(dimensions, pixels).unwrap()
    }

    fn fnv1a64(values: &[u8]) -> u64 {
        values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, value| {
            (hash ^ u64::from(*value)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    #[test]
    fn mean_filter_clips_window_at_boundaries() {
        let image = GrayImage::new(
            ImageDimensions {
                width: 2,
                height: 2,
            },
            vec![0, 10, 20, 30],
        )
        .unwrap();
        assert_eq!(mean_filter(&image, 1).values(), &[15.0; 4]);
    }

    #[test]
    fn sobel_detects_reference_gradients() {
        let standardized = local_standardize_default(&procedural_image());
        let gradients = sobel_gradients(&standardized);
        assert!((gradients.horizontal()[65] - 353.0).abs() < f64::EPSILON);
        assert!((gradients.vertical()[65] - 251.0).abs() < f64::EPSILON);
        assert!((gradients.horizontal()[1_000] + 265.0).abs() < f64::EPSILON);
        assert!((gradients.vertical()[1_000] - 217.0).abs() < f64::EPSILON);
    }

    #[test]
    fn gabor_kernel_is_zero_mean_and_l1_normalized() {
        let kernel = gabor_kernel(PI / 4.0, 8.0, 3.2, 0.55).unwrap();
        assert_eq!(kernel.size(), 17);
        assert_eq!(kernel.values().len(), 289);
        assert!(kernel.values().iter().sum::<f64>().abs() < 1.0e-12);
        assert!(
            (kernel.values().iter().map(|value| value.abs()).sum::<f64>() - 1.0).abs() < 1.0e-12
        );
    }

    #[test]
    fn matches_python_reference_preprocessing_checksums() {
        let image = procedural_image();
        assert_eq!(fnv1a64(image.pixels()), 0xe61a_b1b6_a6c4_47a5);

        let standardized = local_standardize_default(&image);
        assert_eq!(fnv1a64(standardized.pixels()), 0x3166_75aa_5f61_ccbe);

        let field = orientation_and_coherence_default(&standardized);
        assert_eq!(
            fnv1a64(field.orientation_image().pixels()),
            0x3c42_1158_c648_5876
        );
        assert_eq!(
            fnv1a64(field.coherence_image().pixels()),
            0xfc2b_f615_fbae_adcf
        );

        let gabor = gabor_bank_default(&image).unwrap();
        assert_eq!(fnv1a64(gabor.pixels()), 0x2fcf_d634_f6c4_0131);
    }

    #[test]
    fn rejects_invalid_configurations() {
        assert_eq!(
            contrast_stretch(&procedural_image(), 99.0, 1.0),
            Err(PreprocessError::InvalidPercentiles)
        );
        assert_eq!(
            gabor_bank(
                &procedural_image(),
                GaborConfig {
                    orientations: 0,
                    ..GaborConfig::default()
                }
            ),
            Err(PreprocessError::InvalidGaborConfig)
        );
    }
}
