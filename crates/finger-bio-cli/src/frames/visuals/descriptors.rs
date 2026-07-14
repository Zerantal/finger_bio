use super::drawing::paste_rgb_tile;
use super::{
    DESCRIPTOR_ONE, DESCRIPTOR_UNUSED, DESCRIPTOR_ZERO, Feature, GalleryTile, gallery_tile_from_rgb,
};

pub(super) fn descriptor_gallery_tiles(features: &[Feature]) -> Vec<GalleryTile> {
    if features.is_empty() {
        return Vec::new();
    }

    let features = &features[..features.len().min(32)];
    let columns = features.len().clamp(1, 8);
    let rows = features.len().div_ceil(columns);
    let gap = 2;

    vec![
        descriptor_bits_sheet(features, columns, rows, gap),
        spectral_descriptor_sheet(features, columns, rows, gap),
    ]
}

fn descriptor_bits_sheet(
    features: &[Feature],
    columns: usize,
    rows: usize,
    gap: usize,
) -> GalleryTile {
    let bit_side = 16;
    let width = columns * bit_side + (columns - 1) * gap;
    let height = rows * bit_side + (rows - 1) * gap;
    let mut pixels = vec![128; width * height * 3];

    for (index, feature) in features.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        paste_rgb_tile(
            &mut pixels,
            width,
            bit_side,
            bit_side,
            &descriptor_bits_rgb(feature, bit_side),
            column * (bit_side + gap),
            row * (bit_side + gap),
        );
    }

    gallery_tile_from_rgb("Descriptor bits", width, height, pixels)
}

fn spectral_descriptor_sheet(
    features: &[Feature],
    columns: usize,
    rows: usize,
    gap: usize,
) -> GalleryTile {
    let spectral_width = 20;
    let spectral_height = 20;
    let width = columns * spectral_width + (columns - 1) * gap;
    let height = rows * spectral_height + (rows - 1) * gap;
    let mut pixels = vec![128; width * height * 3];

    for (index, feature) in features.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        let spectral = spectral_tile(feature);
        paste_rgb_tile(
            &mut pixels,
            width,
            spectral_width,
            spectral_height,
            &colorize_spectral_tile(&spectral),
            column * (spectral_width + gap),
            row * (spectral_height + gap),
        );
    }

    gallery_tile_from_rgb("Spectral descriptors", width, height, pixels)
}

fn descriptor_bits_rgb(feature: &Feature, side: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(side * side * 3);
    for index in 0..side * side {
        let color = if index >= feature.descriptor.bit_len() {
            DESCRIPTOR_UNUSED
        } else if feature.descriptor.bytes()[index / 8] & (1 << (7 - index % 8)) != 0 {
            DESCRIPTOR_ONE
        } else {
            DESCRIPTOR_ZERO
        };
        pixels.extend(color);
    }
    pixels
}

fn spectral_tile(feature: &Feature) -> Vec<u8> {
    let mut grid = [0.0; 25];
    let mut spectral_index = 0;
    for y in 0..5 {
        for x in 0..5 {
            if x != 0 || y != 0 {
                if let Some(value) = feature.spectral.get(spectral_index) {
                    grid[y * 5 + x] = *value;
                }
                spectral_index += 1;
            }
        }
    }
    scale_grid(&grid, 5, 5, 4)
}

fn scale_grid(values: &[f64], width: usize, height: usize, scale: usize) -> Vec<u8> {
    let minimum = values.iter().copied().reduce(f64::min).unwrap_or(0.0);
    let maximum = values.iter().copied().reduce(f64::max).unwrap_or(1.0);
    let span = if maximum > minimum {
        maximum - minimum
    } else {
        1.0
    };
    let output_width = width * scale;
    let mut output = vec![128; output_width * height * scale];
    for y in 0..height {
        for x in 0..width {
            let value = clamp_visual((values[y * width + x] - minimum) * 255.0 / span);
            for output_y in 0..scale {
                for output_x in 0..scale {
                    output[(y * scale + output_y) * output_width + x * scale + output_x] = value;
                }
            }
        }
    }
    output
}

fn colorize_spectral_tile(tile: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(tile.len() * 3);
    for value in tile {
        output.extend(viridis_like(*value));
    }
    output
}

fn viridis_like(value: u8) -> [u8; 3] {
    let value = f64::from(value) / 255.0;
    let (start, end, fraction) = if value <= 0.5 {
        ([68.0, 1.0, 84.0], [33.0, 145.0, 140.0], value * 2.0)
    } else {
        (
            [33.0, 145.0, 140.0],
            [253.0, 231.0, 37.0],
            (value - 0.5) * 2.0,
        )
    };
    [
        (start[0] + (end[0] - start[0]) * fraction + 0.5) as u8,
        (start[1] + (end[1] - start[1]) * fraction + 0.5) as u8,
        (start[2] + (end[2] - start[2]) * fraction + 0.5) as u8,
    ]
}

fn clamp_visual(value: f64) -> u8 {
    if value <= 0.0 {
        0
    } else if value >= 255.0 {
        255
    } else {
        (value + 0.5) as u8
    }
}
