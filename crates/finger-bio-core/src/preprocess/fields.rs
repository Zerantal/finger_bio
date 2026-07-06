use std::f64::consts::PI;

use crate::{GrayImage, ImageDimensions};

use super::filters::{clamp_u8, image_from_pixels};

/// A row-major scalar field associated with an image.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarField {
    pub(super) dimensions: ImageDimensions,
    pub(super) values: Vec<f64>,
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

    /// Render a field expected to contain values in `[0, 1]` as grayscale.
    #[must_use]
    pub fn unit_image(&self) -> GrayImage {
        image_from_pixels(
            self.dimensions,
            self.values
                .iter()
                .map(|value| clamp_u8(value * 255.0))
                .collect(),
        )
    }
}

/// Horizontal and vertical Sobel gradient fields.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientField {
    pub(super) dimensions: ImageDimensions,
    pub(super) horizontal: Vec<f64>,
    pub(super) vertical: Vec<f64>,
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
    pub(super) dimensions: ImageDimensions,
    pub(super) orientations: Vec<f64>,
    pub(super) coherence: Vec<f64>,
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
    pub(super) size: usize,
    pub(super) values: Vec<f64>,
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
