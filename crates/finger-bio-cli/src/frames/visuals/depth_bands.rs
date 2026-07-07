use super::{GalleryTile, GrayImage, gallery_tile_from_rgb};

const DEPTH_BAND_CAPTIONS: [&str; 4] = [
    "Depth band 1 darkest quartile",
    "Depth band 2 lower-mid quartile",
    "Depth band 3 upper-mid quartile",
    "Depth band 4 brightest quartile",
];

pub(super) fn depth_band_gallery_tiles(image: &GrayImage) -> Vec<GalleryTile> {
    let thresholds = quartile_thresholds(image.pixels());
    DEPTH_BAND_CAPTIONS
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
        .collect()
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
}
