use std::fs;
use std::path::Path;

use super::*;

pub(super) struct FrameGallery {
    pub(super) name: String,
    pub(super) flow_relative_path: String,
    pub(super) assets: Vec<GalleryAsset>,
}

pub(super) struct GalleryAsset {
    pub(super) caption: &'static str,
    pub(super) relative_path: String,
    pub(super) legend: Vec<LegendEntry>,
}

pub(super) struct GalleryTile {
    pub(super) caption: &'static str,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<u8>,
    pub(super) annotations: Vec<GalleryAnnotation>,
    pub(super) legend: Vec<LegendEntry>,
}

#[derive(Clone)]
pub(super) enum GalleryAnnotation {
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
}

#[derive(Clone)]
pub(super) struct LegendEntry {
    pub(super) color: [u8; 3],
    pub(super) label: &'static str,
}

impl LegendEntry {
    pub(super) fn new(color: [u8; 3], label: &'static str) -> Self {
        Self { color, label }
    }
}

pub(super) fn gallery_tile_from_gray(caption: &'static str, image: &GrayImage) -> GalleryTile {
    gallery_tile_from_rgb(
        caption,
        image.width(),
        image.height(),
        gray_to_rgb(image.pixels()),
    )
}

pub(super) fn gallery_tile_from_rgb(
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

pub(super) fn gallery_tile_from_rgb_with_annotations(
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

pub(super) fn gallery_tile_with_annotations(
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

pub(super) fn write_frame_gallery_assets(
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
        let (width, height, pixels) = render_gallery_tile(tile, SCALE);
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

pub(super) fn render_gallery_tile(tile: &GalleryTile, scale: usize) -> (usize, usize, Vec<u8>) {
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

pub(super) fn write_descriptor_index_markdown(
    output: &Path,
    galleries: &[FrameGallery],
) -> AppResult<()> {
    let mut markdown = String::from(
        "# Descriptor galleries\n\n\
         These diagnostics are generated from the descriptor/topology pipeline. \
         Images are rendered at 4x frame resolution so annotations can be drawn \
         above the source-pixel grid.\n\n\
         See [`flow.md`](flow.md) for artifact-lineage flowcharts using the same images.\n\n",
    );

    for gallery in galleries {
        markdown.push_str(&format!("## {}\n\n", gallery.name));
        for chunk in gallery.assets.chunks(3) {
            markdown.push_str("| | | |\n| --- | --- | --- |\n");
            markdown.push('|');
            for asset in chunk {
                markdown.push(' ');
                markdown.push_str(&gallery_table_cell(&gallery.name, asset));
                markdown.push_str(" |");
            }
            for _ in chunk.len()..3 {
                markdown.push_str("  |");
            }
            markdown.push_str("\n\n");
        }
    }

    fs::write(output.join("index.md"), markdown)?;
    Ok(())
}

pub(super) fn write_descriptor_flow_markdown(
    output: &Path,
    galleries: &[FrameGallery],
) -> AppResult<()> {
    let mut markdown = String::from(
        "# Descriptor artifact flow\n\n\
         Each section shows how the per-frame diagnostic images relate to one \
         another. The flowcharts are rendered as PNG files by `finger-bio` so \
         they work in Markdown viewers that cannot render Mermaid image nodes. \
         Arrows describe artifact lineage only; real frame stitching still uses \
         descriptors and derived topology rather than source-image comparison. \
         Several overlay tiles are drawn on top of the raw frame; those raw \
         backing-image relationships are implicit so the rendered flow can stay \
         planar and non-crossing.\n\n\
         See [`index.md`](index.md) for the individual image tiles as a plain gallery.\n\n",
    );

    for gallery in galleries {
        markdown.push_str(&format!("## {}\n\n", gallery.name));
        markdown.push_str(&format!(
            "![{} artifact flow]({})\n\n",
            markdown_escape_attr(&gallery.name),
            markdown_escape_attr(&gallery.flow_relative_path),
        ));
    }

    fs::write(output.join("flow.md"), markdown)?;
    Ok(())
}

fn gallery_table_cell(frame_name: &str, asset: &GalleryAsset) -> String {
    let mut cell = format!(
        "<img src=\"{}\" alt=\"{}: {}\" /><br><strong>{}</strong>",
        markdown_escape_attr(&asset.relative_path),
        markdown_escape_attr(frame_name),
        markdown_escape_attr(asset.caption),
        markdown_escape_html(asset.caption),
    );
    for entry in &asset.legend {
        cell.push_str(&format!(
            "<br><span style=\"color: rgb({}, {}, {});\">■</span> {}",
            entry.color[0],
            entry.color[1],
            entry.color[2],
            markdown_escape_html(entry.label),
        ));
    }
    cell
}

fn markdown_escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn markdown_escape_attr(value: &str) -> String {
    markdown_escape_html(value).replace('"', "&quot;")
}
