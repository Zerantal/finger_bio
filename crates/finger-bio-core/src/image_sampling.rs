use crate::GrayImage;

/// Clamp and round a floating-point intensity into an 8-bit grayscale sample.
#[must_use]
pub fn clamp_u8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round_ties_even() as u8
}

/// Bilinearly sample an image, clamping coordinates to the image bounds.
#[must_use]
pub fn sample_bilinear_clamped(image: &GrayImage, x: f64, y: f64) -> f64 {
    let x = x.clamp(0.0, (image.width() - 1) as f64);
    let y = y.clamp(0.0, (image.height() - 1) as f64);
    sample_bilinear_in_bounds(image, x, y)
}

/// Bilinearly sample an image, returning `fallback` for out-of-bounds coordinates.
#[must_use]
pub fn sample_bilinear_or(image: &GrayImage, x: f64, y: f64, fallback: f64) -> f64 {
    sample_bilinear_checked(image, x, y).unwrap_or(fallback)
}

/// Bilinearly sample an image, returning `None` for out-of-bounds coordinates.
#[must_use]
pub fn sample_bilinear_checked(image: &GrayImage, x: f64, y: f64) -> Option<f64> {
    if !(0.0..=(image.width() - 1) as f64).contains(&x)
        || !(0.0..=(image.height() - 1) as f64).contains(&y)
    {
        return None;
    }
    Some(sample_bilinear_in_bounds(image, x, y))
}

/// Bilinearly sample an image as an 8-bit value, returning `None` out of bounds.
#[must_use]
pub fn sample_bilinear_u8_checked(image: &GrayImage, x: f64, y: f64) -> Option<u8> {
    sample_bilinear_checked(image, x, y).map(|value| value.round().clamp(0.0, 255.0) as u8)
}

fn sample_bilinear_in_bounds(image: &GrayImage, x: f64, y: f64) -> f64 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fraction_x = x - x0 as f64;
    let fraction_y = y - y0 as f64;
    let pixels = image.pixels();
    let top = f64::from(pixels[y0 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(pixels[y0 * image.width() + x1]) * fraction_x;
    let bottom = f64::from(pixels[y1 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(pixels[y1 * image.width() + x1]) * fraction_x;
    top * (1.0 - fraction_y) + bottom * fraction_y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageDimensions;

    fn test_image() -> GrayImage {
        GrayImage::new(
            ImageDimensions {
                width: 2,
                height: 2,
            },
            vec![0, 100, 200, 255],
        )
        .unwrap()
    }

    #[test]
    fn bilinear_checked_rejects_out_of_bounds() {
        let image = test_image();
        assert_eq!(sample_bilinear_checked(&image, -0.1, 0.0), None);
        assert_eq!(sample_bilinear_checked(&image, 0.0, 2.0), None);
    }

    #[test]
    fn bilinear_clamped_uses_edge_values_out_of_bounds() {
        let image = test_image();
        assert_eq!(sample_bilinear_clamped(&image, -10.0, 0.0), 0.0);
        assert_eq!(sample_bilinear_clamped(&image, 10.0, 10.0), 255.0);
    }

    #[test]
    fn bilinear_interpolates_center() {
        let image = test_image();
        assert_eq!(sample_bilinear_checked(&image, 0.5, 0.5), Some(138.75));
        assert_eq!(sample_bilinear_u8_checked(&image, 0.5, 0.5), Some(139));
    }
}
