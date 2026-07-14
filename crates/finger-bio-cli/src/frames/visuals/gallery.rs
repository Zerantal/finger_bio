use std::fs;
use std::path::Path;

use crate::image_output::{gray_to_rgb, save_rgb_png};

use super::drawing::{
    draw_cross_rgb_fine, draw_filled_rgb_circle_fine, draw_rgb_arrow_fine, draw_rgb_circle_fine,
    draw_rgb_line_fine, fill_rect_rgb,
};
use super::flow::write_frame_flow_png;
use super::{AppResult, GrayImage};

pub(in crate::frames) struct FrameGallery {
    pub(in crate::frames) name: String,
    pub(in crate::frames) flow_relative_path: String,
    pub(in crate::frames) assets: Vec<GalleryAsset>,
}

pub(in crate::frames) struct GalleryAsset {
    pub(in crate::frames) caption: &'static str,
    pub(in crate::frames) relative_path: String,
    pub(in crate::frames) legend: Vec<LegendEntry>,
}

pub(in crate::frames) struct GalleryTile {
    pub(in crate::frames) caption: &'static str,
    pub(in crate::frames) width: usize,
    pub(in crate::frames) height: usize,
    pub(in crate::frames) pixels: Vec<u8>,
    pub(in crate::frames) annotations: Vec<GalleryAnnotation>,
    pub(in crate::frames) legend: Vec<LegendEntry>,
}

#[derive(Clone)]
pub(in crate::frames) enum GalleryAnnotation {
    Cross {
        x: f64,
        y: f64,
        color: [u8; 3],
        radius: f64,
        width: usize,
    },
    Line {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        color: [u8; 3],
        width: usize,
    },
    Arrow {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        color: [u8; 3],
        width: usize,
    },
    Circle {
        x: f64,
        y: f64,
        radius: f64,
        color: [u8; 3],
        width: usize,
    },
    ScaledCircle {
        x: f64,
        y: f64,
        radius: f64,
        color: [u8; 3],
        width: usize,
    },
    FilledCircle {
        x: f64,
        y: f64,
        radius: f64,
        color: [u8; 3],
    },
}

#[derive(Clone)]
pub(in crate::frames) struct LegendEntry {
    pub(in crate::frames) color: [u8; 3],
    pub(in crate::frames) label: &'static str,
}

impl LegendEntry {
    pub(super) fn new(color: [u8; 3], label: &'static str) -> Self {
        Self { color, label }
    }
}

pub(in crate::frames) fn gallery_tile_from_gray(
    caption: &'static str,
    image: &GrayImage,
) -> GalleryTile {
    gallery_tile_from_rgb(
        caption,
        image.width(),
        image.height(),
        gray_to_rgb(image.pixels()),
    )
}

pub(in crate::frames) fn gallery_tile_from_rgb(
    caption: &'static str,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
) -> GalleryTile {
    GalleryTile {
        caption,
        width,
        height,
        pixels,
        annotations: Vec::new(),
        legend: Vec::new(),
    }
}

pub(in crate::frames) fn gallery_tile_from_rgb_with_annotations(
    caption: &'static str,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    annotations: Vec<GalleryAnnotation>,
    legend: Vec<LegendEntry>,
) -> GalleryTile {
    GalleryTile {
        caption,
        width,
        height,
        pixels,
        annotations,
        legend,
    }
}

pub(in crate::frames) fn gallery_tile_with_annotations(
    caption: &'static str,
    image: &GrayImage,
    annotations: Vec<GalleryAnnotation>,
    legend: Vec<LegendEntry>,
) -> GalleryTile {
    GalleryTile {
        caption,
        width: image.width(),
        height: image.height(),
        pixels: gray_to_rgb(image.pixels()),
        annotations,
        legend,
    }
}

pub(in crate::frames) fn write_frame_gallery_assets(
    output: &Path,
    name: &str,
    tiles: &[GalleryTile],
) -> AppResult<FrameGallery> {
    const SCALE: usize = 4;

    let frame_dir = output.join(name);
    fs::create_dir_all(&frame_dir)?;
    let mut assets = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let file_name = format!("{}.png", gallery_tile_slug(tile.caption));
        let scale = gallery_tile_render_scale(tile.caption, SCALE);
        let (width, height, pixels) = render_gallery_tile(tile, scale);
        save_rgb_png(&frame_dir.join(&file_name), width, height, &pixels)?;
        assets.push(GalleryAsset {
            caption: tile.caption,
            relative_path: format!("{name}/{file_name}"),
            legend: tile.legend.clone(),
        });
    }
    let flow_relative_path = write_frame_flow_png(output, name, tiles)?;
    Ok(FrameGallery {
        name: name.to_owned(),
        flow_relative_path,
        assets,
    })
}

fn gallery_tile_render_scale(caption: &str, default_scale: usize) -> usize {
    match caption {
        "Topology skeleton"
        | "Ridge course vectors"
        | "Legacy skeleton overlay"
        | "RidgeMap graph" => 1,
        _ => default_scale,
    }
}

pub(in crate::frames) fn render_gallery_tile(
    tile: &GalleryTile,
    scale: usize,
) -> (usize, usize, Vec<u8>) {
    let width = tile.width * scale;
    let height = tile.height * scale;
    let mut pixels = vec![0; width * height * 3];
    paste_upscaled_rgb_tile(
        &mut pixels,
        width,
        height,
        tile.width,
        tile.height,
        &tile.pixels,
        0,
        0,
        scale,
    );
    draw_gallery_annotations(&mut pixels, width, height, &tile.annotations, 0, 0, scale);
    (width, height, pixels)
}

#[allow(clippy::too_many_arguments)]
fn paste_upscaled_rgb_tile(
    output: &mut [u8],
    output_width: usize,
    output_height: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
    scale: usize,
) {
    for y in 0..tile_height {
        for x in 0..tile_width {
            let tile_index = (y * tile_width + x) * 3;
            let color = [tile[tile_index], tile[tile_index + 1], tile[tile_index + 2]];
            fill_rect_rgb(
                output,
                output_width,
                output_height,
                offset_x + x * scale,
                offset_y + y * scale,
                scale,
                scale,
                color,
            );
        }
    }
}

fn draw_gallery_annotations(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    annotations: &[GalleryAnnotation],
    offset_x: usize,
    offset_y: usize,
    scale: usize,
) {
    let map_x = |x: f64| offset_x as f64 + (x + 0.5) * scale as f64;
    let map_y = |y: f64| offset_y as f64 + (y + 0.5) * scale as f64;
    for annotation in annotations {
        match *annotation {
            GalleryAnnotation::Cross {
                x,
                y,
                color,
                radius,
                width: line_width,
            } => draw_cross_rgb_fine(
                pixels,
                width,
                height,
                map_x(x),
                map_y(y),
                radius,
                line_width,
                color,
            ),
            GalleryAnnotation::Line {
                x0,
                y0,
                x1,
                y1,
                color,
                width: line_width,
            } => draw_rgb_line_fine(
                pixels,
                width,
                height,
                map_x(x0),
                map_y(y0),
                map_x(x1),
                map_y(y1),
                line_width,
                color,
            ),
            GalleryAnnotation::Arrow {
                x0,
                y0,
                x1,
                y1,
                color,
                width: line_width,
            } => draw_rgb_arrow_fine(
                pixels,
                width,
                height,
                map_x(x0),
                map_y(y0),
                map_x(x1),
                map_y(y1),
                line_width,
                color,
            ),
            GalleryAnnotation::Circle {
                x,
                y,
                radius,
                color,
                width: line_width,
            } => draw_rgb_circle_fine(
                pixels,
                width,
                height,
                map_x(x),
                map_y(y),
                radius,
                line_width,
                color,
            ),
            GalleryAnnotation::ScaledCircle {
                x,
                y,
                radius,
                color,
                width: line_width,
            } => draw_rgb_circle_fine(
                pixels,
                width,
                height,
                map_x(x),
                map_y(y),
                radius * scale as f64,
                line_width,
                color,
            ),
            GalleryAnnotation::FilledCircle {
                x,
                y,
                radius,
                color,
            } => draw_filled_rgb_circle_fine(
                pixels,
                width,
                height,
                map_x(x),
                map_y(y),
                radius,
                color,
            ),
        }
    }
}

fn gallery_tile_slug(caption: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in caption.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
    }
    if slug.ends_with('-') {
        slug.pop();
    }
    slug
}
