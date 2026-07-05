use std::path::Path;

use finger_bio_core::{Feature, GrayImage, ImageDimensions};

use super::{AppResult, MosaicPatch};

pub(super) fn write_feature_visualizations(
    patch: &MosaicPatch,
    output: &Path,
    maximum_tiles: usize,
) -> AppResult<()> {
    draw_features(&patch.raw.image, &patch.features)
        .save_pgm(output.join(format!("{}-features.pgm", patch.raw.name)))?;
    save_rgb_png(
        &output.join(format!("{}-features.png", patch.raw.name)),
        patch.raw.image.width(),
        patch.raw.image.height(),
        &draw_features_color(&patch.raw.image, &patch.features),
    )?;
    let features = &patch.features[..patch.features.len().min(maximum_tiles)];
    if features.is_empty() {
        return Ok(());
    }
    let columns = features.len().clamp(1, 8);
    let rows = features.len().div_ceil(columns);
    let gap = 2;
    let bit_side = 16;
    let bit_width = columns * bit_side + (columns - 1) * gap;
    let bit_height = rows * bit_side + (rows - 1) * gap;
    let mut bit_sheet = vec![128; bit_width * bit_height];
    let mut bit_sheet_color = vec![128; bit_width * bit_height * 3];
    let spectral_width = 20;
    let spectral_height = 20;
    let sheet_width = columns * spectral_width + (columns - 1) * gap;
    let sheet_height = rows * spectral_height + (rows - 1) * gap;
    let mut spectral_sheet = vec![128; sheet_width * sheet_height];
    let mut spectral_sheet_color = vec![128; sheet_width * sheet_height * 3];
    for (index, feature) in features.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        paste_tile(
            &mut bit_sheet,
            bit_width,
            bit_side,
            bit_side,
            &descriptor_bits_pixels(feature, bit_side),
            column * (bit_side + gap),
            row * (bit_side + gap),
        );
        paste_rgb_tile(
            &mut bit_sheet_color,
            bit_width,
            bit_side,
            bit_side,
            &descriptor_bits_rgb(feature, bit_side),
            column * (bit_side + gap),
            row * (bit_side + gap),
        );
        let spectral = spectral_tile(feature);
        paste_tile(
            &mut spectral_sheet,
            sheet_width,
            spectral_width,
            spectral_height,
            &spectral,
            column * (spectral_width + gap),
            row * (spectral_width + gap),
        );
        paste_rgb_tile(
            &mut spectral_sheet_color,
            sheet_width,
            spectral_width,
            spectral_height,
            &colorize_spectral_tile(&spectral),
            column * (spectral_width + gap),
            row * (spectral_width + gap),
        );
    }
    GrayImage::new(
        ImageDimensions {
            width: bit_width,
            height: bit_height,
        },
        bit_sheet,
    )?
    .save_pgm(output.join(format!("{}-descriptor-bits.pgm", patch.raw.name)))?;
    save_rgb_png(
        &output.join(format!("{}-descriptor-bits.png", patch.raw.name)),
        bit_width,
        bit_height,
        &bit_sheet_color,
    )?;
    GrayImage::new(
        ImageDimensions {
            width: sheet_width,
            height: sheet_height,
        },
        spectral_sheet,
    )?
    .save_pgm(output.join(format!("{}-spectral.pgm", patch.raw.name)))?;
    save_rgb_png(
        &output.join(format!("{}-spectral.png", patch.raw.name)),
        sheet_width,
        sheet_height,
        &spectral_sheet_color,
    )?;
    Ok(())
}

fn draw_features(image: &GrayImage, features: &[Feature]) -> GrayImage {
    let mut pixels = image.pixels().to_vec();
    for feature in features {
        for delta_y in -1_isize..=1 {
            let y = feature.y as isize + delta_y;
            if y >= 0 && y < image.height() as isize {
                pixels[y as usize * image.width() + feature.x] = 255;
            }
        }
        for delta_x in -1_isize..=1 {
            let x = feature.x as isize + delta_x;
            if x >= 0 && x < image.width() as isize {
                pixels[feature.y * image.width() + x as usize] = 255;
            }
        }
        let end_x = (feature.x as f64 + feature.angle.cos() * 5.0).round_ties_even() as isize;
        let end_y = (feature.y as f64 + feature.angle.sin() * 5.0).round_ties_even() as isize;
        let start_x = feature.x as isize;
        let start_y = feature.y as isize;
        let steps = (end_x - start_x).abs().max((end_y - start_y).abs()).max(1);
        for step in 0..=steps {
            let x = (start_x as f64 + (end_x - start_x) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            let y = (start_y as f64 + (end_y - start_y) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            if x >= 0 && y >= 0 && x < image.width() as isize && y < image.height() as isize {
                pixels[y as usize * image.width() + x as usize] = 0;
            }
        }
    }
    GrayImage::new(image.dimensions(), pixels).expect("overlay dimensions remain unchanged")
}

fn draw_features_color(image: &GrayImage, features: &[Feature]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(image.pixels().len() * 3);
    for value in image.pixels() {
        pixels.extend([*value; 3]);
    }
    for feature in features {
        let coherence = feature.coherence.clamp(0.0, 1.0);
        let marker = [
            (255.0 - coherence * 191.0) as u8,
            (64.0 + coherence * 166.0) as u8,
            (64.0 + coherence * 56.0) as u8,
        ];
        for delta_y in -1_isize..=1 {
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                feature.x as isize,
                feature.y as isize + delta_y,
                marker,
            );
        }
        for delta_x in -1_isize..=1 {
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                feature.x as isize + delta_x,
                feature.y as isize,
                marker,
            );
        }
        let end_x = (feature.x as f64 + feature.angle.cos() * 5.0).round_ties_even() as isize;
        let end_y = (feature.y as f64 + feature.angle.sin() * 5.0).round_ties_even() as isize;
        let start_x = feature.x as isize;
        let start_y = feature.y as isize;
        let steps = (end_x - start_x).abs().max((end_y - start_y).abs()).max(1);
        for step in 0..=steps {
            let x = (start_x as f64 + (end_x - start_x) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            let y = (start_y as f64 + (end_y - start_y) as f64 * step as f64 / steps as f64)
                .round_ties_even() as isize;
            set_rgb(
                &mut pixels,
                image.width(),
                image.height(),
                x,
                y,
                [32, 190, 255],
            );
        }
    }
    pixels
}

fn set_rgb(pixels: &mut [u8], width: usize, height: usize, x: isize, y: isize, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
        let index = (y as usize * width + x as usize) * 3;
        pixels[index..index + 3].copy_from_slice(&color);
    }
}

fn descriptor_bits_pixels(feature: &Feature, side: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(side * side);
    for index in 0..side * side {
        if index >= feature.descriptor.bit_len() {
            pixels.push(128);
        } else {
            let value = feature.descriptor.bytes()[index / 8];
            pixels.push(if value & (1 << (7 - index % 8)) != 0 {
                255
            } else {
                0
            });
        }
    }
    pixels
}

fn descriptor_bits_rgb(feature: &Feature, side: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(side * side * 3);
    for index in 0..side * side {
        let color = if index >= feature.descriptor.bit_len() {
            [128, 128, 128]
        } else if feature.descriptor.bytes()[index / 8] & (1 << (7 - index % 8)) != 0 {
            [245, 158, 11]
        } else {
            [37, 99, 235]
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

fn paste_tile(
    output: &mut [u8],
    output_width: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
) {
    for y in 0..tile_height {
        let output_start = (offset_y + y) * output_width + offset_x;
        let tile_start = y * tile_width;
        output[output_start..output_start + tile_width]
            .copy_from_slice(&tile[tile_start..tile_start + tile_width]);
    }
}

fn paste_rgb_tile(
    output: &mut [u8],
    output_width: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
) {
    for y in 0..tile_height {
        let output_start = ((offset_y + y) * output_width + offset_x) * 3;
        let tile_start = y * tile_width * 3;
        output[output_start..output_start + tile_width * 3]
            .copy_from_slice(&tile[tile_start..tile_start + tile_width * 3]);
    }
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

fn save_rgb_png(path: &Path, width: usize, height: usize, pixels: &[u8]) -> AppResult<()> {
    image::save_buffer(
        path,
        pixels,
        width as u32,
        height as u32,
        image::ColorType::Rgb8,
    )?;
    Ok(())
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
