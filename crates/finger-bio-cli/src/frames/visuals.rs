use std::path::Path;

use crate::image_output::gray_to_rgb;

use super::*;

mod annotations;
mod descriptors;
mod drawing;
mod flow;
mod gallery;
mod markdown;

use annotations::*;
use descriptors::descriptor_gallery_tiles;
use drawing::*;
pub(super) use gallery::{
    FrameGallery, GalleryAnnotation, GalleryAsset, GalleryTile, LegendEntry,
    gallery_tile_from_gray, gallery_tile_from_rgb, gallery_tile_from_rgb_with_annotations,
    gallery_tile_with_annotations, render_gallery_tile, write_frame_gallery_assets,
};
pub(super) use markdown::{write_descriptor_flow_markdown, write_descriptor_index_markdown};

pub(super) fn write_frame_feature_visualizations(
    frame: &FrameInput,
    name: &str,
    output: &Path,
) -> AppResult<FrameGallery> {
    let mut tiles = vec![
        gallery_tile_from_gray("Raw frame", &frame.raw),
        gallery_tile_from_gray("Gabor", &frame.topology_gabor),
        gallery_tile_from_gray("Foreground confidence", &frame.foreground),
        gallery_tile_with_annotations(
            "Descriptor keypoints",
            &frame.raw,
            feature_annotations(&frame.features),
            vec![LegendEntry::new([255, 196, 64], "keypoint")],
        ),
        gallery_tile_with_annotations(
            "Hard topology events",
            &frame.raw,
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new([34, 211, 238], "ending + direction"),
                LegendEntry::new([244, 63, 94], "bifurcation arms"),
                LegendEntry::new([74, 222, 128], "gap"),
            ],
        ),
        gallery_tile_from_gray("Topology binary", &frame.topology_binary),
        gallery_tile_from_gray("Topology uncertainty", &frame.topology_uncertainty),
        gallery_tile_from_rgb(
            "Topology evidence",
            frame.topology_binary.width(),
            frame.topology_binary.height(),
            topology_evidence_rgb(&frame.topology_binary, &frame.topology_uncertainty),
        ),
        gallery_tile_from_rgb_with_annotations(
            "Topology orientation field",
            frame.topology_gabor.width(),
            frame.topology_gabor.height(),
            gray_to_rgb(frame.topology_gabor.pixels()),
            topology_orientation_field_annotations(
                frame.topology_gabor.width(),
                frame.topology_gabor.height(),
                &frame.topology_orientation,
                &frame.topology_coherence,
            ),
            vec![LegendEntry::new([34, 211, 238], "local ridge/valley axis")],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Topology anchor descriptors",
            frame.topology_gabor.width(),
            frame.topology_gabor.height(),
            gray_to_rgb(frame.topology_gabor.pixels()),
            topology_anchor_descriptor_annotations(frame),
            vec![
                LegendEntry::new([244, 63, 94], "bifurcation anchor + arms"),
                LegendEntry::new([34, 211, 238], "ending anchor + direction"),
                LegendEntry::new([74, 222, 128], "hard-ridge descriptor sample axis"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Skeleton overlay",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, [255, 255, 0]),
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new([255, 255, 0], "skeleton"),
                LegendEntry::new([34, 211, 238], "ending + direction"),
                LegendEntry::new([244, 63, 94], "bifurcation arms"),
                LegendEntry::new([74, 222, 128], "gap"),
            ],
        ),
        gallery_tile_with_annotations(
            "Topology endpoints",
            &frame.raw,
            endpoint_annotations(&frame.topology_endpoints),
            vec![
                LegendEntry::new([34, 211, 238], "ordinary endpoint"),
                LegendEntry::new([96, 165, 250], "border endpoint"),
                LegendEntry::new([232, 121, 249], "uncertain endpoint"),
            ],
        ),
        gallery_tile_with_annotations(
            "Soft topology",
            &frame.raw,
            soft_topology_annotations(&frame.topology_soft),
            vec![
                LegendEntry::new([74, 222, 128], "continuation"),
                LegendEntry::new([232, 121, 249], "junction arms"),
                LegendEntry::new([250, 204, 21], "branch anomaly"),
            ],
        ),
        gallery_tile_with_annotations(
            "Junction candidates",
            &frame.raw,
            topology_candidate_annotations(
                &frame.topology_junction_candidates,
                &frame.topology_junction_rejections,
                &frame.topology,
            ),
            vec![
                LegendEntry::new([251, 146, 60], "candidate"),
                LegendEntry::new([249, 115, 22], "rejected sustained arms"),
                LegendEntry::new([244, 63, 94], "accepted bifurcation"),
                LegendEntry::new([34, 211, 238], "accepted ending"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Trace mask overlay",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_trace_mask, [255, 128, 0]),
            topology_candidate_annotations(
                &frame.topology_trace_junction_candidates,
                &[],
                &frame.topology,
            ),
            vec![
                LegendEntry::new([255, 128, 0], "trace mask"),
                LegendEntry::new([251, 146, 60], "trace candidate arms"),
                LegendEntry::new([244, 63, 94], "accepted bifurcation"),
                LegendEntry::new([34, 211, 238], "accepted ending"),
            ],
        ),
        gallery_tile_with_annotations(
            "Trace junction candidates",
            &frame.raw,
            topology_candidate_annotations(
                &frame.topology_trace_junction_candidates,
                &[],
                &frame.topology,
            ),
            vec![
                LegendEntry::new([251, 146, 60], "trace candidate"),
                LegendEntry::new([244, 63, 94], "accepted bifurcation"),
                LegendEntry::new([34, 211, 238], "accepted ending"),
            ],
        ),
    ];
    if frame.features.is_empty() {
        return write_frame_gallery_assets(output, name, &tiles);
    }
    tiles.extend(descriptor_gallery_tiles(&frame.features));
    write_frame_gallery_assets(output, name, &tiles)
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    rect_width: usize,
    rect_height: usize,
    color: [u8; 3],
) {
    let end_y = (y + rect_height).min(height);
    let end_x = (x + rect_width).min(width);
    for yy in y..end_y {
        for xx in x..end_x {
            let index = (yy * width + xx) * 3;
            pixels[index..index + 3].copy_from_slice(&color);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_wrapped_centered_text_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    max_width: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let max_chars = (max_width / (6 * scale)).max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        let proposed_len = if current.is_empty() {
            word.len()
        } else {
            current.len() + 1 + word.len()
        };
        if proposed_len > max_chars && !current.is_empty() {
            lines.push(current);
            current = word.to_owned();
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    for (index, line) in lines.iter().take(3).enumerate() {
        let line_width = text_width(line, scale);
        let line_x = x + max_width.saturating_sub(line_width) / 2;
        draw_text_rgb(
            pixels,
            width,
            height,
            line_x,
            y + index * 8 * scale,
            line,
            scale,
            color,
        );
    }
}

fn draw_text_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let mut cursor = x;
    for character in text.chars() {
        draw_char_rgb(pixels, width, height, cursor, y, character, scale, color);
        cursor += 6 * scale;
    }
}

fn draw_char_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    character: char,
    scale: usize,
    color: [u8; 3],
) {
    for (glyph_y, row) in glyph_5x7(character).iter().enumerate() {
        for glyph_x in 0..5 {
            if row & (1 << (4 - glyph_x)) != 0 {
                fill_rect_rgb(
                    pixels,
                    width,
                    height,
                    x + glyph_x * scale,
                    y + glyph_y * scale,
                    scale,
                    scale,
                    color,
                );
            }
        }
    }
}

fn text_width(text: &str, scale: usize) -> usize {
    text.chars().count().saturating_mul(6).saturating_sub(1) * scale
}

fn glyph_5x7(character: char) -> [u8; 7] {
    match character.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b00110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        ' ' => [0; 7],
        _ => [0b11111, 0b00001, 0b00010, 0b00100, 0b00100, 0, 0b00100],
    }
}

fn draw_mask_overlay_color(image: &GrayImage, mask: &GrayImage, color: [u8; 3]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(image.pixels().len() * 3);
    for (value, keep) in image.pixels().iter().zip(mask.pixels()) {
        if *keep > 0 {
            pixels.extend(color);
        } else {
            pixels.extend([*value; 3]);
        }
    }
    pixels
}

fn topology_evidence_rgb(hard_ridge: &GrayImage, uncertainty: &GrayImage) -> Vec<u8> {
    hard_ridge
        .pixels()
        .iter()
        .zip(uncertainty.pixels())
        .flat_map(|(ridge, uncertain)| {
            let value = if *ridge != 0 {
                0
            } else if *uncertain != 0 {
                127
            } else {
                255
            };
            [value, value, value]
        })
        .collect()
}
