use super::{GalleryTile, GrayImage, gallery_tile_from_rgb};

const DEPTH_BAND_CAPTIONS: [&str; 4] = [
    "Depth band 1 darkest quartile",
    "Depth band 2 lower-mid quartile",
    "Depth band 3 upper-mid quartile",
    "Depth band 4 brightest quartile",
];

const CONTACT_EXTREME_CAPTIONS: [(&str, ContactExtreme); 6] = [
    ("Contact peak 90th", ContactExtreme::Peak(0.90)),
    ("Contact peak 95th", ContactExtreme::Peak(0.95)),
    ("Contact peak 98th", ContactExtreme::Peak(0.98)),
    ("Contact low 90th", ContactExtreme::Low(0.90)),
    ("Contact low 95th", ContactExtreme::Low(0.95)),
    ("Contact low 98th", ContactExtreme::Low(0.98)),
];

#[derive(Clone, Copy)]
enum ContactExtreme {
    Peak(f64),
    Low(f64),
}

pub(super) fn depth_band_gallery_tiles(image: &GrayImage) -> Vec<GalleryTile> {
    let thresholds = quartile_thresholds(image.pixels());
    let mut tiles = DEPTH_BAND_CAPTIONS
        .into_iter()
        .enumerate()
        .map(|(band, caption)| {
            gallery_tile_from_rgb(
                caption,
                image.width(),
                image.height(),
                depth_band_rgb(image.pixels(), thresholds, band),
            )
        })
        .collect::<Vec<_>>();
    let mut sorted = image.pixels().to_vec();
    sorted.sort_unstable();
    tiles.extend(
        CONTACT_EXTREME_CAPTIONS
            .into_iter()
            .map(|(caption, extreme)| {
                gallery_tile_from_rgb(
                    caption,
                    image.width(),
                    image.height(),
                    contact_extreme_rgb(image.pixels(), &sorted, extreme),
                )
            }),
    );
    tiles
}

fn depth_band_rgb(pixels: &[u8], thresholds: [u8; 3], band: usize) -> Vec<u8> {
    let mut output = Vec::with_capacity(pixels.len() * 3);
    for value in pixels {
        let selected = match band {
            0 => *value <= thresholds[0],
            1 => thresholds[0] < *value && *value <= thresholds[1],
            2 => thresholds[1] < *value && *value <= thresholds[2],
            _ => thresholds[2] < *value,
        };
        if selected {
            output.extend([0, 0, 0]);
        } else {
            output.extend([255, 255, 255]);
        }
    }
    output
}

fn contact_extreme_rgb(pixels: &[u8], sorted: &[u8], extreme: ContactExtreme) -> Vec<u8> {
    let threshold = contact_extreme_threshold(sorted, extreme);
    let mut output = Vec::with_capacity(pixels.len() * 3);
    for value in pixels {
        let selected = match extreme {
            ContactExtreme::Peak(_) => *value >= threshold,
            ContactExtreme::Low(_) => *value <= threshold,
        };
        if selected {
            output.extend([0, 0, 0]);
        } else {
            output.extend([255, 255, 255]);
        }
    }
    output
}

fn contact_extreme_threshold(sorted: &[u8], extreme: ContactExtreme) -> u8 {
    if sorted.is_empty() {
        return 0;
    }
    match extreme {
        ContactExtreme::Peak(percentile) => percentile_nearest_rank(sorted, percentile),
        ContactExtreme::Low(percentile) => percentile_nearest_rank(sorted, 1.0 - percentile),
    }
}

fn quartile_thresholds(pixels: &[u8]) -> [u8; 3] {
    if pixels.is_empty() {
        return [0, 0, 0];
    }
    let mut sorted = pixels.to_vec();
    sorted.sort_unstable();
    [
        percentile_nearest_rank(&sorted, 0.25),
        percentile_nearest_rank(&sorted, 0.50),
        percentile_nearest_rank(&sorted, 0.75),
    ]
}

fn percentile_nearest_rank(sorted: &[u8], percentile: f64) -> u8 {
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quartile_thresholds_are_frame_relative() {
        assert_eq!(quartile_thresholds(&[10, 20, 30, 40]), [20, 30, 30]);
        assert_eq!(quartile_thresholds(&[100, 110, 120, 130]), [110, 120, 120]);
    }

    #[test]
    fn contact_extreme_thresholds_are_complementary_frame_percentiles() {
        let pixels = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        assert_eq!(
            contact_extreme_threshold(&pixels, ContactExtreme::Peak(0.90)),
            90
        );
        assert_eq!(
            contact_extreme_threshold(&pixels, ContactExtreme::Peak(0.98)),
            100
        );
        assert_eq!(
            contact_extreme_threshold(&pixels, ContactExtreme::Low(0.90)),
            10
        );
        assert_eq!(
            contact_extreme_threshold(&pixels, ContactExtreme::Low(0.98)),
            0
        );
    }
}
