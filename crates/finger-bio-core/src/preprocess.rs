//! Fingerprint image normalization, ridge orientation, coherence, and Gabor filtering.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod fields;
mod filters;
mod foreground;
mod gabor;
mod types;

pub use fields::*;
pub use filters::*;
pub use foreground::*;
pub use gabor::*;
pub use types::*;

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::{GrayImage, ImageDimensions};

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
    fn foreground_confidence_separates_flat_and_textured_regions() {
        let dimensions = ImageDimensions {
            width: 16,
            height: 16,
        };
        let pixels = (0..dimensions.height)
            .flat_map(|y| {
                (0..dimensions.width).map(move |x| {
                    if x < 8 {
                        128
                    } else if (x + y) % 2 == 0 {
                        80
                    } else {
                        176
                    }
                })
            })
            .collect();
        let image = GrayImage::new(dimensions, pixels).unwrap();
        let confidence = foreground_confidence(&image, 2, 5.0, 20.0, 0);

        assert!(confidence.values()[3 * dimensions.width + 3].abs() < f64::EPSILON);
        assert!((confidence.values()[8 * dimensions.width + 12] - 1.0).abs() < f64::EPSILON);

        let masked = apply_confidence(&image, &confidence);
        assert_eq!(masked.pixels()[3 * dimensions.width + 3], 128);
        assert_eq!(masked.pixels()[8 * dimensions.width + 12], 80);
    }

    #[test]
    fn ridge_foreground_rejects_an_isolated_step_edge() {
        let dimensions = ImageDimensions {
            width: 48,
            height: 48,
        };
        let ridges = GrayImage::new(
            dimensions,
            (0..dimensions.height)
                .flat_map(|_| {
                    (0..dimensions.width).map(|x| match x % 8 {
                        0..=1 => 68,
                        2..=5 => 128,
                        _ => 188,
                    })
                })
                .collect(),
        )
        .unwrap();
        let edge = GrayImage::new(
            dimensions,
            (0..dimensions.height)
                .flat_map(|_| (0..dimensions.width).map(|x| if x < 24 { 68 } else { 188 }))
                .collect(),
        )
        .unwrap();

        let ridge_mask = ridge_foreground_confidence(&ridges, 7, 5.0, 12.0, 2, 2);
        let edge_mask = ridge_foreground_confidence(&edge, 7, 5.0, 12.0, 2, 2);
        let ridge_coverage =
            ridge_mask.values().iter().sum::<f64>() / ridge_mask.values().len() as f64;
        let edge_coverage =
            edge_mask.values().iter().sum::<f64>() / edge_mask.values().len() as f64;

        assert!(ridge_coverage > 0.25);
        assert!(edge_coverage < ridge_coverage * 0.1);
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
