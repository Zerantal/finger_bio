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
mod palette;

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
use palette::*;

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
            vec![LegendEntry::new(KEYPOINT, "keypoint")],
        ),
        gallery_tile_with_annotations(
            "Hard topology events",
            &frame.raw,
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new(ENDING, "ending + direction"),
                LegendEntry::new(BIFURCATION, "bifurcation arms"),
                LegendEntry::new(GAP, "gap"),
            ],
        ),
        gallery_tile_from_gray("Topology binary", &frame.topology_binary),
        gallery_tile_from_gray("Topology binary cleaned", &frame.topology_binary_cleaned),
        gallery_tile_from_gray("Topology uncertainty", &frame.topology_uncertainty),
        gallery_tile_from_gray("Raw topology skeleton", &frame.topology_raw_skeleton),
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
            vec![LegendEntry::new(ENDING, "local ridge/valley axis")],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Topology anchor descriptors",
            frame.topology_gabor.width(),
            frame.topology_gabor.height(),
            gray_to_rgb(frame.topology_gabor.pixels()),
            topology_anchor_descriptor_annotations(frame),
            vec![
                LegendEntry::new(BIFURCATION, "bifurcation anchor + arms"),
                LegendEntry::new(ENDING, "ending anchor + direction"),
                LegendEntry::new(GAP, "hard-ridge descriptor sample axis"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Effective adjacency graph",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, SKELETON_MUTED),
            effective_adjacency_annotations(frame),
            vec![
                LegendEntry::new(ADJACENCY_ORTHOGONAL, "orthogonal kept edge"),
                LegendEntry::new(ADJACENCY_DIAGONAL, "diagonal kept edge"),
                LegendEntry::new(SKELETON_MUTED, "skeleton pixel"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Skeleton overlay",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, SKELETON),
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new(SKELETON, "skeleton"),
                LegendEntry::new(ENDING, "ending + direction"),
                LegendEntry::new(BIFURCATION, "bifurcation arms"),
                LegendEntry::new(GAP, "gap"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Ridge course vectors",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, SKELETON_VECTOR_BG),
            ridge_course_vector_annotations(frame),
            vec![
                LegendEntry::new(SKELETON_VECTOR_BG, "skeleton"),
                LegendEntry::new(RIDGE_COURSE, "ridge-course orientation"),
                LegendEntry::new(RIDGE_SAMPLE, "sample point"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "RidgeMap graph",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_skeleton, SKELETON_MUTED),
            ridge_map_annotations(frame),
            vec![
                LegendEntry::new(RIDGE_COURSE, "observed course"),
                LegendEntry::new(RIDGE_INTERPOLATED, "interpolated course/anchor"),
                LegendEntry::new(RIDGEMAP_JUNCTION, "junction + graph arms"),
                LegendEntry::new(RIDGEMAP_SPUR, "spur junction"),
                LegendEntry::new(RIDGEMAP_ENDPOINT, "endpoint node"),
                LegendEntry::new(RIDGEMAP_BOUNDARY_EXIT, "boundary-exit arrow"),
            ],
        ),
        gallery_tile_with_annotations(
            "Topology endpoints",
            &frame.raw,
            endpoint_annotations(&frame.topology_endpoints),
            vec![
                LegendEntry::new(ENDPOINT_ORDINARY, "ordinary endpoint"),
                LegendEntry::new(ENDPOINT_BORDER, "border endpoint"),
                LegendEntry::new(ENDPOINT_UNCERTAIN, "uncertain endpoint"),
            ],
        ),
        gallery_tile_with_annotations(
            "Soft topology",
            &frame.raw,
            soft_topology_annotations(&frame.topology_soft),
            vec![
                LegendEntry::new(SOFT_CONTINUATION, "continuation"),
                LegendEntry::new(SOFT_JUNCTION, "junction arms"),
                LegendEntry::new(BRANCH_ANOMALY, "branch anomaly"),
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
                LegendEntry::new(CANDIDATE, "candidate"),
                LegendEntry::new(REJECTED, "rejected sustained arms"),
                LegendEntry::new(BIFURCATION, "accepted bifurcation"),
                LegendEntry::new(ENDING, "accepted ending"),
            ],
        ),
        gallery_tile_from_rgb_with_annotations(
            "Trace mask overlay",
            frame.raw.width(),
            frame.raw.height(),
            draw_mask_overlay_color(&frame.raw, &frame.topology_trace_mask, TRACE_MASK),
            topology_candidate_annotations(
                &frame.topology_trace_junction_candidates,
                &[],
                &frame.topology,
            ),
            vec![
                LegendEntry::new(TRACE_MASK, "trace mask"),
                LegendEntry::new(CANDIDATE, "trace candidate arms"),
                LegendEntry::new(BIFURCATION, "accepted bifurcation"),
                LegendEntry::new(ENDING, "accepted ending"),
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
                LegendEntry::new(CANDIDATE, "trace candidate"),
                LegendEntry::new(BIFURCATION, "accepted bifurcation"),
                LegendEntry::new(ENDING, "accepted ending"),
            ],
        ),
    ]);
    if let Some(tile) = high_res_topology_skeleton_tile(frame) {
        tiles.push(tile);
    }
    if frame.features.is_empty() {
        return write_frame_gallery_assets(output, name, &tiles);
    }
    tiles.extend(descriptor_gallery_tiles(&frame.features));
    write_frame_gallery_assets(output, name, &tiles)
}

fn high_res_topology_skeleton_tile(frame: &FrameInput) -> Option<GalleryTile> {
    if frame.topology_raw_skeleton_high_res.dimensions() == frame.topology_raw_skeleton.dimensions()
    {
        None
    } else {
        Some(gallery_tile_from_gray(
            "Raw topology skeleton high-res",
            &frame.topology_raw_skeleton_high_res,
        ))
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
