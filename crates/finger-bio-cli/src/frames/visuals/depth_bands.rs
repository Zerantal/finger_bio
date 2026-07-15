use std::collections::VecDeque;

use crate::common::{CONTACT_BLOB_MAX_PER_MASK, CONTACT_BLOB_MIN_AREA};

use super::{
    CONTACT_BLOB, CONTACT_SELECTED, CONTACT_UNSELECTED, GalleryAnnotation, GalleryTile, GrayImage,
    LegendEntry, gallery_tile_from_rgb_with_annotations,
};

const CONTACT_EXTREME_CAPTIONS: [(&str, ContactExtreme); 2] = [
    ("Contact peak 98th", ContactExtreme::Peak(0.98)),
    ("Contact low 98th", ContactExtreme::Low(0.98)),
];

#[derive(Clone, Copy)]
enum ContactExtreme {
    Peak(f64),
    Low(f64),
}

pub(super) fn contact_extreme_gallery_tiles(image: &GrayImage) -> Vec<GalleryTile> {
    let mut sorted = image.pixels().to_vec();
    sorted.sort_unstable();
    CONTACT_EXTREME_CAPTIONS
        .into_iter()
        .map(|(caption, extreme)| {
            let mask = contact_extreme_mask(image.pixels(), &sorted, extreme);
            gallery_tile_from_rgb_with_annotations(
                caption,
                image.width(),
                image.height(),
                contact_mask_rgb(&mask),
                contact_blob_annotations(&mask, image.width(), image.height()),
                vec![LegendEntry::new(CONTACT_BLOB, "contact blob centroid")],
            )
        })
        .collect()
}

fn contact_extreme_mask(pixels: &[u8], sorted: &[u8], extreme: ContactExtreme) -> Vec<bool> {
    let threshold = contact_extreme_threshold(sorted, extreme);
    pixels
        .iter()
        .map(|value| match extreme {
            ContactExtreme::Peak(_) => *value >= threshold,
            ContactExtreme::Low(_) => *value <= threshold,
        })
        .collect()
}

fn contact_mask_rgb(mask: &[bool]) -> Vec<u8> {
    let mut output = Vec::with_capacity(mask.len() * 3);
    for selected in mask {
        output.extend(if *selected {
            CONTACT_SELECTED
        } else {
            CONTACT_UNSELECTED
        });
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

fn percentile_nearest_rank(sorted: &[u8], percentile: f64) -> u8 {
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn contact_blob_annotations(mask: &[bool], width: usize, height: usize) -> Vec<GalleryAnnotation> {
    let mut visited = vec![false; mask.len()];
    let mut blobs = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if visited[start] || !mask[start] {
                continue;
            }
            let blob = trace_blob(mask, width, height, start, &mut visited);
            if blob.area < CONTACT_BLOB_MIN_AREA {
                continue;
            }
            blobs.push(blob);
        }
    }
    blobs.sort_by(|left, right| {
        right
            .area
            .cmp(&left.area)
            .then_with(|| left.first_index.cmp(&right.first_index))
    });
    blobs
        .into_iter()
        .take(CONTACT_BLOB_MAX_PER_MASK)
        .map(|blob| GalleryAnnotation::ScaledCircle {
            x: blob.centroid_x,
            y: blob.centroid_y,
            radius: blob_radius(blob.area),
            color: CONTACT_BLOB,
            width: 2,
        })
        .collect()
}

fn blob_radius(area: usize) -> f64 {
    ((area as f64 / std::f64::consts::PI).sqrt() + 1.5).clamp(3.0, 8.0)
}

struct ContactBlob {
    first_index: usize,
    area: usize,
    centroid_x: f64,
    centroid_y: f64,
}

fn trace_blob(
    mask: &[bool],
    width: usize,
    height: usize,
    start: usize,
    visited: &mut [bool],
) -> ContactBlob {
    let mut queue = VecDeque::from([start]);
    visited[start] = true;
    let mut area = 0usize;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    while let Some(index) = queue.pop_front() {
        let x = index % width;
        let y = index / width;
        area += 1;
        sum_x += x as f64;
        sum_y += y as f64;
        for ny in y.saturating_sub(1)..=(y + 1).min(height.saturating_sub(1)) {
            for nx in x.saturating_sub(1)..=(x + 1).min(width.saturating_sub(1)) {
                if nx == x && ny == y {
                    continue;
                }
                let next = ny * width + nx;
                if !visited[next] && mask[next] {
                    visited[next] = true;
                    queue.push_back(next);
                }
            }
        }
    }
    ContactBlob {
        first_index: start,
        area,
        centroid_x: sum_x / area as f64,
        centroid_y: sum_y / area as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_extreme_thresholds_are_complementary_frame_percentiles() {
        let pixels = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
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

    #[test]
    fn contact_blob_annotations_ignore_tiny_components() {
        let mask = vec![
            true, true, false, false, false, //
            true, true, false, true, false, //
            false, false, false, false, false,
        ];

        assert_eq!(contact_blob_annotations(&mask, 5, 3).len(), 1);
    }
}
