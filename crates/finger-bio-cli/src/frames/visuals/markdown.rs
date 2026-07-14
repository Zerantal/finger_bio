use std::fs;
use std::path::Path;

use super::{AppResult, FrameGallery, GalleryAsset};

pub(in crate::frames) fn write_descriptor_index_markdown(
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

pub(in crate::frames) fn write_descriptor_flow_markdown(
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
        "<img src=\"{}\" alt=\"{}: {}\" width=\"512\" /><br><strong>{}</strong>",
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
