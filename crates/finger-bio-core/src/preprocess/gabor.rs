use std::f64::consts::PI;

use crate::GrayImage;

use super::{
    GaborConfig, GaborKernel, GradientField, OrientationField, PreprocessError, ScalarField,
    filters::{clamp_u8, image_from_pixels, stretch_validated},
    local_standardize_default,
};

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
