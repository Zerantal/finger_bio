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
    topology_feature_source: TopologyFeatureSource,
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
        gallery_tile_from_gray("Topology binary", &frame.topology_binary),
        gallery_tile_from_gray("Topology binary cleaned", &frame.topology_binary_cleaned),
        gallery_tile_from_gray("Topology uncertainty", &frame.topology_uncertainty),
        gallery_tile_from_rgb(
            "Topology skeleton",
            frame.topology_raw_skeleton_high_res.width(),
            frame.topology_raw_skeleton_high_res.height(),
            topology_skeleton_rgb(frame),
        ),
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
            topology_anchor_descriptor_annotations(frame, topology_feature_source),
            vec![
                LegendEntry::new(BIFURCATION, "bifurcation anchor + arms"),
                LegendEntry::new(ENDING, "ending anchor + direction"),
                LegendEntry::new(GAP, "hard-ridge descriptor sample axis"),
            ],
        ),
        native_skeleton_overlay_tile(
            "Ridge course vectors",
            frame,
            SKELETON_VECTOR_BG,
            ridge_course_vector_annotations(frame),
            vec![
                LegendEntry::new(SKELETON_VECTOR_BG, "skeleton"),
                LegendEntry::new(RIDGE_COURSE, "ridge-course orientation"),
                LegendEntry::new(RIDGE_SAMPLE, "sample point"),
            ],
        ),
    ]);
    match topology_feature_source {
        TopologyFeatureSource::Legacy => tiles.extend(legacy_topology_gallery_tiles(frame)),
        TopologyFeatureSource::RidgeMap => tiles.extend(ridgemap_topology_gallery_tiles(frame)),
    }
    if frame.features.is_empty() {
        return write_frame_gallery_assets(output, name, &tiles);
    }
    tiles.extend(descriptor_gallery_tiles(&frame.features));
    write_frame_gallery_assets(output, name, &tiles)
}

fn legacy_topology_gallery_tiles(frame: &FrameInput) -> Vec<GalleryTile> {
    vec![
        gallery_tile_with_annotations(
            "Legacy hard topology events",
            &frame.raw,
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new(ENDING, "ending + direction"),
                LegendEntry::new(BIFURCATION, "bifurcation arms"),
                LegendEntry::new(GAP, "gap"),
            ],
        ),
        native_skeleton_overlay_tile(
            "Legacy skeleton overlay",
            frame,
            SKELETON,
            topology_annotations(&frame.topology),
            vec![
                LegendEntry::new(SKELETON, "skeleton"),
                LegendEntry::new(ENDING, "ending + direction"),
                LegendEntry::new(BIFURCATION, "bifurcation arms"),
                LegendEntry::new(GAP, "gap"),
            ],
        ),
        gallery_tile_with_annotations(
            "Legacy topology endpoints",
            &frame.raw,
            endpoint_annotations(&frame.topology_endpoints),
            vec![
                LegendEntry::new(ENDPOINT_ORDINARY, "ordinary endpoint"),
                LegendEntry::new(ENDPOINT_BORDER, "border endpoint"),
                LegendEntry::new(ENDPOINT_UNCERTAIN, "uncertain endpoint"),
            ],
        ),
        gallery_tile_with_annotations(
            "Legacy soft topology",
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
    ]
}

fn ridgemap_topology_gallery_tiles(frame: &FrameInput) -> Vec<GalleryTile> {
    vec![
        gallery_tile_with_annotations(
            "RidgeMap hard topology events",
            &frame.raw,
            topology_annotations(&frame.ridgemap_topology),
            vec![
                LegendEntry::new(ENDING, "ending + direction"),
                LegendEntry::new(BIFURCATION, "bifurcation arms"),
                LegendEntry::new(GAP, "gap"),
            ],
        ),
        native_skeleton_overlay_tile(
            "RidgeMap skeleton overlay",
            frame,
            SKELETON,
            topology_annotations(&frame.ridgemap_topology),
            vec![
                LegendEntry::new(SKELETON, "skeleton"),
                LegendEntry::new(ENDING, "ending + direction"),
                LegendEntry::new(BIFURCATION, "bifurcation arms"),
                LegendEntry::new(GAP, "gap"),
            ],
        ),
        native_skeleton_overlay_tile(
            "RidgeMap graph",
            frame,
            SKELETON_MUTED,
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
            "RidgeMap topology endpoints",
            &frame.raw,
            endpoint_annotations(&frame.ridgemap_endpoints),
            vec![
                LegendEntry::new(ENDPOINT_ORDINARY, "ordinary endpoint"),
                LegendEntry::new(ENDPOINT_BORDER, "border endpoint"),
                LegendEntry::new(ENDPOINT_UNCERTAIN, "uncertain endpoint"),
            ],
        ),
        gallery_tile_with_annotations(
            "RidgeMap soft topology",
            &frame.raw,
            soft_topology_annotations(&frame.ridgemap_soft_topology),
            vec![
                LegendEntry::new(SOFT_CONTINUATION, "continuation"),
                LegendEntry::new(SOFT_JUNCTION, "junction arms"),
                LegendEntry::new(BRANCH_ANOMALY, "branch anomaly"),
            ],
        ),
    ]
}

fn native_skeleton_overlay_tile(
    caption: &'static str,
    frame: &FrameInput,
    skeleton_color: [u8; 3],
    annotations: Vec<GalleryAnnotation>,
    legend: Vec<LegendEntry>,
) -> GalleryTile {
    let skeleton = &frame.topology_raw_skeleton_high_res;
    let (scale_x, scale_y) = native_skeleton_scale(frame);
    gallery_tile_from_rgb_with_annotations(
        caption,
        skeleton.width(),
        skeleton.height(),
        draw_mask_overlay_color(&frame.raw, skeleton, skeleton_color),
        scale_annotations(annotations, scale_x, scale_y),
        legend,
    )
}

fn draw_mask_overlay_color(image: &GrayImage, mask: &GrayImage, color: [u8; 3]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(mask.pixels().len() * 3);
    for y in 0..mask.height() {
        let source_y = y * image.height() / mask.height();
        for x in 0..mask.width() {
            let source_x = x * image.width() / mask.width();
            let value = image.pixels()[source_y * image.width() + source_x];
            let keep = mask.pixels()[y * mask.width() + x];
            if keep > 0 {
                pixels.extend(color);
            } else {
                pixels.extend([value; 3]);
            }
        }
    }
    pixels
}

fn native_skeleton_scale(frame: &FrameInput) -> (f64, f64) {
    (
        frame.topology_raw_skeleton_high_res.width() as f64 / frame.raw.width() as f64,
        frame.topology_raw_skeleton_high_res.height() as f64 / frame.raw.height() as f64,
    )
}

fn scale_annotations(
    annotations: Vec<GalleryAnnotation>,
    scale_x: f64,
    scale_y: f64,
) -> Vec<GalleryAnnotation> {
    annotations
        .into_iter()
        .map(|annotation| match annotation {
            GalleryAnnotation::Cross {
                x,
                y,
                color,
                radius,
                width,
            } => GalleryAnnotation::Cross {
                x: x * scale_x,
                y: y * scale_y,
                color,
                radius,
                width,
            },
            GalleryAnnotation::Line {
                x0,
                y0,
                x1,
                y1,
                color,
                width,
            } => GalleryAnnotation::Line {
                x0: x0 * scale_x,
                y0: y0 * scale_y,
                x1: x1 * scale_x,
                y1: y1 * scale_y,
                color,
                width,
            },
            GalleryAnnotation::Arrow {
                x0,
                y0,
                x1,
                y1,
                color,
                width,
            } => GalleryAnnotation::Arrow {
                x0: x0 * scale_x,
                y0: y0 * scale_y,
                x1: x1 * scale_x,
                y1: y1 * scale_y,
                color,
                width,
            },
            GalleryAnnotation::Circle {
                x,
                y,
                radius,
                color,
                width,
            } => GalleryAnnotation::Circle {
                x: x * scale_x,
                y: y * scale_y,
                radius,
                color,
                width,
            },
            GalleryAnnotation::FilledCircle {
                x,
                y,
                radius,
                color,
            } => GalleryAnnotation::FilledCircle {
                x: x * scale_x,
                y: y * scale_y,
                radius,
                color,
            },
        })
        .collect()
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

fn topology_skeleton_rgb(frame: &FrameInput) -> Vec<u8> {
    let width = frame.topology_raw_skeleton_high_res.width();
    let height = frame.topology_raw_skeleton_high_res.height();
    let mut pixels = vec![0; width * height * 3];
    for &(from, to) in &frame.topology_effective_adjacency_edges_high_res {
        let from_x = (from % width) as f64;
        let from_y = (from / width) as f64;
        let to_x = (to % width) as f64;
        let to_y = (to / width) as f64;
        draw_rgb_line_fine(
            &mut pixels,
            width,
            height,
            from_x,
            from_y,
            to_x,
            to_y,
            1,
            [255, 255, 255],
        );
    }
    pixels
}
