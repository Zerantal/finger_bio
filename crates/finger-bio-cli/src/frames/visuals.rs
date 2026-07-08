use std::path::Path;

use crate::image_output::gray_to_rgb;

use super::*;

mod annotations;
mod depth_bands;
mod descriptors;
mod drawing;
mod flow;
mod gallery;
mod markdown;

use annotations::*;
use depth_bands::contact_extreme_gallery_tiles;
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
    include_depth_band_visuals: bool,
) -> AppResult<FrameGallery> {
    let mut tiles = vec![gallery_tile_from_gray("Raw frame", &frame.raw)];
    if include_depth_band_visuals {
        tiles.extend(contact_extreme_gallery_tiles(&frame.raw));
    }
    tiles.extend([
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
        gallery_tile_from_rgb_with_annotations(
            "Ridge course vectors",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, [128, 128, 128]),
            ridge_course_vector_annotations(frame),
            vec![
                LegendEntry::new([128, 128, 128], "skeleton"),
                LegendEntry::new([16, 185, 129], "ridge-course orientation"),
                LegendEntry::new([250, 204, 21], "sample point"),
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
    ]);
    if frame.features.is_empty() {
        return write_frame_gallery_assets(output, name, &tiles);
    }
    tiles.extend(descriptor_gallery_tiles(&frame.features));
    write_frame_gallery_assets(output, name, &tiles)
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
