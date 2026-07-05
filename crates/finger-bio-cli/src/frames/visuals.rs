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
    let features = &frame.features[..frame.features.len().min(32)];
    let columns = features.len().clamp(1, 8);
    let rows = features.len().div_ceil(columns);
    let gap = 2;
    let bit_side = 16;
    let bit_width = columns * bit_side + (columns - 1) * gap;
    let bit_height = rows * bit_side + (rows - 1) * gap;
    let mut bit_sheet_color = vec![128; bit_width * bit_height * 3];
    let spectral_width = 20;
    let spectral_height = 20;
    let sheet_width = columns * spectral_width + (columns - 1) * gap;
    let sheet_height = rows * spectral_height + (rows - 1) * gap;
    let mut spectral_sheet_color = vec![128; sheet_width * sheet_height * 3];
    for (index, feature) in features.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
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
        paste_rgb_tile(
            &mut spectral_sheet_color,
            sheet_width,
            spectral_width,
            spectral_height,
            &colorize_spectral_tile(&spectral),
            column * (spectral_width + gap),
            row * (spectral_height + gap),
        );
    }
    tiles.push(gallery_tile_from_rgb(
        "Descriptor bits",
        bit_width,
        bit_height,
        bit_sheet_color,
    ));
    tiles.push(gallery_tile_from_rgb(
        "Spectral descriptors",
        sheet_width,
        sheet_height,
        spectral_sheet_color,
    ));
    write_frame_gallery_assets(output, name, &tiles)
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

struct FlowNodeSpec {
    id: &'static str,
    caption: &'static str,
    x: usize,
    y: usize,
}

struct FlowEdgeSpec {
    from: &'static str,
    to: &'static str,
}

fn write_frame_flow_png(output: &Path, name: &str, tiles: &[GalleryTile]) -> AppResult<String> {
    const WIDTH: usize = 1_400;
    const HEIGHT: usize = 1_340;
    const NODE_WIDTH: usize = 180;
    const NODE_HEIGHT: usize = 220;
    const IMAGE_MAX_WIDTH: usize = 150;
    const IMAGE_MAX_HEIGHT: usize = 150;

    let flow_dir = output.join("flow");
    fs::create_dir_all(&flow_dir)?;
    let mut pixels = vec![15; WIDTH * HEIGHT * 3];
    for chunk in pixels.chunks_mut(3) {
        chunk.copy_from_slice(&[15, 23, 42]);
    }
    draw_text_rgb(
        &mut pixels,
        WIDTH,
        HEIGHT,
        32,
        24,
        &format!("{name} descriptor artifact flow"),
        3,
        [248, 250, 252],
    );
    draw_text_rgb(
        &mut pixels,
        WIDTH,
        HEIGHT,
        32,
        58,
        "arrows show primary diagnostic image lineage",
        2,
        [203, 213, 225],
    );

    let nodes = flow_node_specs();
    let edges = flow_edge_specs();
    draw_flow_edges_rectilinear(
        &mut pixels,
        WIDTH,
        HEIGHT,
        &nodes,
        &edges,
        tiles,
        NODE_WIDTH,
        NODE_HEIGHT,
    );

    for node in nodes {
        if let Some(tile) = tile_by_caption(tiles, node.caption) {
            draw_flow_node(
                &mut pixels,
                WIDTH,
                HEIGHT,
                &node,
                tile,
                NODE_WIDTH,
                NODE_HEIGHT,
                IMAGE_MAX_WIDTH,
                IMAGE_MAX_HEIGHT,
            );
        }
    }

    let file_name = format!("{name}-flow.png");
    save_rgb_png(&flow_dir.join(&file_name), WIDTH, HEIGHT, &pixels)?;
    Ok(format!("flow/{file_name}"))
}

fn flow_node_specs() -> Vec<FlowNodeSpec> {
    vec![
        FlowNodeSpec {
            id: "raw",
            caption: "Raw frame",
            x: 32,
            y: 520,
        },
        FlowNodeSpec {
            id: "gabor",
            caption: "Gabor",
            x: 260,
            y: 280,
        },
        FlowNodeSpec {
            id: "foreground",
            caption: "Foreground confidence",
            x: 260,
            y: 760,
        },
        FlowNodeSpec {
            id: "topology_binary",
            caption: "Topology binary",
            x: 488,
            y: 80,
        },
        FlowNodeSpec {
            id: "keypoints",
            caption: "Descriptor keypoints",
            x: 488,
            y: 640,
        },
        FlowNodeSpec {
            id: "topology_uncertainty",
            caption: "Topology uncertainty",
            x: 488,
            y: 360,
        },
        FlowNodeSpec {
            id: "descriptor_bits",
            caption: "Descriptor bits",
            x: 716,
            y: 540,
        },
        FlowNodeSpec {
            id: "topology_evidence",
            caption: "Topology evidence",
            x: 716,
            y: 220,
        },
        FlowNodeSpec {
            id: "topology_orientation",
            caption: "Topology orientation field",
            x: 716,
            y: 20,
        },
        FlowNodeSpec {
            id: "topology_anchor_descriptors",
            caption: "Topology anchor descriptors",
            x: 944,
            y: 20,
        },
        FlowNodeSpec {
            id: "spectral",
            caption: "Spectral descriptors",
            x: 716,
            y: 780,
        },
        FlowNodeSpec {
            id: "trace_mask",
            caption: "Trace mask overlay",
            x: 716,
            y: 1_020,
        },
        FlowNodeSpec {
            id: "skeleton",
            caption: "Skeleton overlay",
            x: 944,
            y: 220,
        },
        FlowNodeSpec {
            id: "trace_junctions",
            caption: "Trace junction candidates",
            x: 944,
            y: 1_020,
        },
        FlowNodeSpec {
            id: "hard_events",
            caption: "Hard topology events",
            x: 1_172,
            y: 100,
        },
        FlowNodeSpec {
            id: "endpoints",
            caption: "Topology endpoints",
            x: 1_172,
            y: 340,
        },
        FlowNodeSpec {
            id: "junctions",
            caption: "Junction candidates",
            x: 1_172,
            y: 580,
        },
        FlowNodeSpec {
            id: "soft_topology",
            caption: "Soft topology",
            x: 1_172,
            y: 820,
        },
    ]
}

fn flow_edge_specs() -> Vec<FlowEdgeSpec> {
    vec![
        FlowEdgeSpec {
            from: "raw",
            to: "gabor",
        },
        FlowEdgeSpec {
            from: "raw",
            to: "foreground",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "keypoints",
        },
        FlowEdgeSpec {
            from: "foreground",
            to: "keypoints",
        },
        FlowEdgeSpec {
            from: "keypoints",
            to: "descriptor_bits",
        },
        FlowEdgeSpec {
            from: "keypoints",
            to: "spectral",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "topology_binary",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "topology_uncertainty",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "topology_orientation",
        },
        FlowEdgeSpec {
            from: "topology_binary",
            to: "topology_evidence",
        },
        FlowEdgeSpec {
            from: "topology_uncertainty",
            to: "topology_evidence",
        },
        FlowEdgeSpec {
            from: "topology_binary",
            to: "skeleton",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "hard_events",
        },
        FlowEdgeSpec {
            from: "topology_orientation",
            to: "hard_events",
        },
        FlowEdgeSpec {
            from: "hard_events",
            to: "topology_anchor_descriptors",
        },
        FlowEdgeSpec {
            from: "topology_orientation",
            to: "topology_anchor_descriptors",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "endpoints",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "junctions",
        },
        FlowEdgeSpec {
            from: "topology_uncertainty",
            to: "soft_topology",
        },
        FlowEdgeSpec {
            from: "skeleton",
            to: "soft_topology",
        },
        FlowEdgeSpec {
            from: "gabor",
            to: "trace_mask",
        },
        FlowEdgeSpec {
            from: "trace_mask",
            to: "trace_junctions",
        },
    ]
}

fn find_flow_node<'a>(nodes: &'a [FlowNodeSpec], id: &str) -> Option<&'a FlowNodeSpec> {
    nodes.iter().find(|node| node.id == id)
}

fn tile_by_caption<'a>(tiles: &'a [GalleryTile], caption: &str) -> Option<&'a GalleryTile> {
    tiles.iter().find(|tile| tile.caption == caption)
}

#[allow(clippy::too_many_arguments)]
fn draw_flow_edges_rectilinear(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    nodes: &[FlowNodeSpec],
    edges: &[FlowEdgeSpec],
    tiles: &[GalleryTile],
    node_width: usize,
    node_height: usize,
) {
    const EDGE_COLOR: [u8; 3] = [148, 163, 184];
    const LINE_WIDTH: usize = 3;

    for source in nodes {
        if tile_by_caption(tiles, source.caption).is_none() {
            continue;
        }
        let mut targets = edges
            .iter()
            .filter(|edge| edge.from == source.id)
            .filter_map(|edge| find_flow_node(nodes, edge.to))
            .filter(|target| tile_by_caption(tiles, target.caption).is_some())
            .collect::<Vec<_>>();
        if targets.is_empty() {
            continue;
        }
        targets.sort_by_key(|target| (target.x, target.y));
        let source_x = (source.x + node_width) as f64;
        let source_y = (source.y + node_height / 2) as f64;
        let bus_x = flow_bus_x(source, &targets, node_width);
        let min_y = targets
            .iter()
            .map(|target| flow_target_y(target, node_height))
            .fold(source_y, f64::min);
        let max_y = targets
            .iter()
            .map(|target| flow_target_y(target, node_height))
            .fold(source_y, f64::max);

        draw_rgb_line_fine(
            pixels, width, height, source_x, source_y, bus_x, source_y, LINE_WIDTH, EDGE_COLOR,
        );
        draw_rgb_line_fine(
            pixels, width, height, bus_x, min_y, bus_x, max_y, LINE_WIDTH, EDGE_COLOR,
        );
        for target in targets {
            let target_x = target.x as f64;
            let target_y = flow_target_y(target, node_height);
            draw_rgb_line_fine(
                pixels, width, height, bus_x, target_y, target_x, target_y, LINE_WIDTH, EDGE_COLOR,
            );
            draw_arrow_head_rgb(
                pixels,
                width,
                height,
                target_x - 1.0,
                target_y,
                0.0,
                LINE_WIDTH,
                EDGE_COLOR,
            );
        }
    }
}

fn flow_bus_x(source: &FlowNodeSpec, targets: &[&FlowNodeSpec], node_width: usize) -> f64 {
    let source_right = (source.x + node_width) as f64;
    let nearest_target_left = targets
        .iter()
        .map(|target| target.x)
        .min()
        .unwrap_or(source.x + node_width) as f64;
    let available = nearest_target_left - source_right;
    if available > 56.0 {
        source_right + available * 0.45
    } else {
        let offset: f64 = match source.id {
            "topology_binary" => 12.0,
            "topology_uncertainty" => 24.0,
            "keypoints" => 36.0,
            "foreground" => 36.0,
            "trace_mask" => 24.0,
            _ => 20.0,
        };
        source_right + offset.min((available - 4.0).max(12.0))
    }
}

fn flow_target_y(target: &FlowNodeSpec, node_height: usize) -> f64 {
    (target.y + node_height / 2) as f64
}

#[allow(clippy::too_many_arguments)]
fn draw_arrow_head_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    angle: f64,
    line_width: usize,
    color: [u8; 3],
) {
    let head = 6.0 + line_width as f64;
    for offset in [150.0_f64.to_radians(), -150.0_f64.to_radians()] {
        draw_rgb_line_fine(
            pixels,
            width,
            height,
            x,
            y,
            x + (angle + offset).cos() * head,
            y + (angle + offset).sin() * head,
            line_width,
            color,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_flow_node(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    node: &FlowNodeSpec,
    tile: &GalleryTile,
    node_width: usize,
    node_height: usize,
    image_max_width: usize,
    image_max_height: usize,
) {
    fill_rect_rgb(
        pixels,
        width,
        height,
        node.x,
        node.y,
        node_width,
        node_height,
        [226, 232, 240],
    );
    fill_rect_rgb(
        pixels,
        width,
        height,
        node.x + 2,
        node.y + 2,
        node_width - 4,
        node_height - 4,
        [30, 41, 59],
    );
    let (rendered_width, rendered_height, rendered_pixels) = render_gallery_tile(tile, 4);
    let (thumb_width, thumb_height, thumb_pixels) = fit_rgb_nearest(
        rendered_width,
        rendered_height,
        &rendered_pixels,
        image_max_width,
        image_max_height,
    );
    let image_x = node.x + (node_width - thumb_width) / 2;
    let image_y = node.y + 12;
    paste_rgb_tile(
        pixels,
        width,
        thumb_width,
        thumb_height,
        &thumb_pixels,
        image_x,
        image_y,
    );
    draw_wrapped_centered_text_rgb(
        pixels,
        width,
        height,
        node.x + 8,
        node.y + image_max_height + 24,
        node_width - 16,
        node.caption,
        2,
        [248, 250, 252],
    );
}

fn fit_rgb_nearest(
    source_width: usize,
    source_height: usize,
    source: &[u8],
    max_width: usize,
    max_height: usize,
) -> (usize, usize, Vec<u8>) {
    let width_scale = max_width as f64 / source_width.max(1) as f64;
    let height_scale = max_height as f64 / source_height.max(1) as f64;
    let scale = width_scale.min(height_scale).min(1.0);
    let output_width = ((source_width as f64 * scale).round() as usize).max(1);
    let output_height = ((source_height as f64 * scale).round() as usize).max(1);
    let mut output = vec![0; output_width * output_height * 3];
    for y in 0..output_height {
        let source_y = ((y as f64 / scale).floor() as usize).min(source_height - 1);
        for x in 0..output_width {
            let source_x = ((x as f64 / scale).floor() as usize).min(source_width - 1);
            let source_index = (source_y * source_width + source_x) * 3;
            let output_index = (y * output_width + x) * 3;
            output[output_index..output_index + 3]
                .copy_from_slice(&source[source_index..source_index + 3]);
        }
    }
    (output_width, output_height, output)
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
                radius * scale as f64,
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
        }
    }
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

fn feature_annotations(features: &[Feature]) -> Vec<GalleryAnnotation> {
    features
        .iter()
        .map(|feature| GalleryAnnotation::Cross {
            x: feature.x as f64,
            y: feature.y as f64,
            color: [255, 196, 64],
            radius: 1.25,
            width: 2,
        })
        .collect()
}

fn endpoint_annotations(endpoints: &[RidgeTopologyEndpoint]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for endpoint in endpoints {
        let color = match endpoint.class {
            RidgeEndpointClass::Ordinary => [34, 211, 238],
            RidgeEndpointClass::BorderTruncated => [96, 165, 250],
            RidgeEndpointClass::UncertaintyTruncated => [232, 121, 249],
        };
        annotations.push(GalleryAnnotation::Cross {
            x: endpoint.x,
            y: endpoint.y,
            color,
            radius: 1.5,
            width: 2,
        });
        annotations.push(GalleryAnnotation::Arrow {
            x0: endpoint.x,
            y0: endpoint.y,
            x1: endpoint.x + endpoint.outward_direction.cos() * 10.0,
            y1: endpoint.y + endpoint.outward_direction.sin() * 10.0,
            color,
            width: 3,
        });
    }
    annotations
}

fn topology_annotations(events: &[RidgeTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            RidgeTopologyKind::Ending => [34, 211, 238],
            RidgeTopologyKind::Bifurcation => [244, 63, 94],
            RidgeTopologyKind::Gap => [74, 222, 128],
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: 2,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn soft_topology_annotations(events: &[SoftTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            SoftTopologyKind::Continuation => [74, 222, 128],
            SoftTopologyKind::Junction => [232, 121, 249],
            SoftTopologyKind::BranchAnomaly => [250, 204, 21],
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: 2,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * soft_topology_direction_length(event.kind),
                y1: event.y + direction.sin() * soft_topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn topology_candidate_annotations(
    candidates: &[RidgeTopologyEvent],
    rejections: &[TopologyJunctionRejection],
    accepted: &[RidgeTopologyEvent],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in candidates {
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color: [251, 146, 60],
            radius: 3.0,
            width: 2,
        });
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * 10.0,
                y1: event.y + direction.sin() * 10.0,
                color: [251, 146, 60],
                width: 2,
            });
        }
    }
    for rejection in rejections {
        annotations.push(GalleryAnnotation::Cross {
            x: rejection.x,
            y: rejection.y,
            color: [249, 115, 22],
            radius: 2.5,
            width: 2,
        });
        for direction in &rejection.sustained_branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: rejection.x,
                y0: rejection.y,
                x1: rejection.x + direction.cos() * 10.0,
                y1: rejection.y + direction.sin() * 10.0,
                color: [249, 115, 22],
                width: 2,
            });
        }
    }
    for event in accepted {
        let color = match event.kind {
            RidgeTopologyKind::Ending => [34, 211, 238],
            RidgeTopologyKind::Bifurcation => [244, 63, 94],
            RidgeTopologyKind::Gap => [74, 222, 128],
        };
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn topology_direction_length(kind: RidgeTopologyKind) -> f64 {
    match kind {
        RidgeTopologyKind::Ending => 10.0,
        RidgeTopologyKind::Bifurcation => 12.0,
        RidgeTopologyKind::Gap => 8.0,
    }
}

fn soft_topology_direction_length(kind: SoftTopologyKind) -> f64 {
    match kind {
        SoftTopologyKind::Continuation => 10.0,
        SoftTopologyKind::Junction | SoftTopologyKind::BranchAnomaly => 12.0,
    }
}

fn topology_orientation_field_annotations(
    width: usize,
    height: usize,
    orientations: &[f64],
    coherence: &[f64],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    let step = 8;
    let half_length = 4.0;
    for y in (step / 2..height).step_by(step) {
        for x in (step / 2..width).step_by(step) {
            let index = y * width + x;
            if index >= orientations.len() || index >= coherence.len() || coherence[index] < 0.10 {
                continue;
            }
            let angle = orientations[index];
            annotations.push(GalleryAnnotation::Line {
                x0: x as f64 - angle.cos() * half_length,
                y0: y as f64 - angle.sin() * half_length,
                x1: x as f64 + angle.cos() * half_length,
                y1: y as f64 + angle.sin() * half_length,
                color: [34, 211, 238],
                width: 2,
            });
        }
    }
    annotations
}

fn topology_anchor_descriptor_annotations(frame: &FrameInput) -> Vec<GalleryAnnotation> {
    let descriptors = frame_topology_anchor_descriptors(std::slice::from_ref(frame));
    let mut annotations = Vec::new();
    for descriptor in &descriptors {
        let anchor_color = match descriptor.kind {
            TopologyAnchorKind::Ending => [34, 211, 238],
            TopologyAnchorKind::Bifurcation => [244, 63, 94],
        };
        annotations.push(GalleryAnnotation::Cross {
            x: descriptor.x,
            y: descriptor.y,
            color: anchor_color,
            radius: 2.5,
            width: 3,
        });
        for direction in &descriptor.branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: descriptor.x,
                y0: descriptor.y,
                x1: descriptor.x + direction.cos() * 12.0,
                y1: descriptor.y + direction.sin() * 12.0,
                color: anchor_color,
                width: 3,
            });
        }
        for cell in &descriptor.cells {
            if !cell.valid {
                continue;
            }
            let (sample_x, sample_y) = topology_anchor_sample_position(descriptor, cell);
            annotations.push(GalleryAnnotation::Cross {
                x: sample_x,
                y: sample_y,
                color: [74, 222, 128],
                radius: 0.8,
                width: 1,
            });
            let angle = descriptor.reference_direction + cell.relative_orientation;
            annotations.push(GalleryAnnotation::Line {
                x0: sample_x - angle.cos() * 3.0,
                y0: sample_y - angle.sin() * 3.0,
                x1: sample_x + angle.cos() * 3.0,
                y1: sample_y + angle.sin() * 3.0,
                color: [74, 222, 128],
                width: 2,
            });
        }
    }
    annotations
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

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_cross_rgb_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    radius: f64,
    line_width: usize,
    color: [u8; 3],
) {
    draw_rgb_line_fine(
        pixels,
        width,
        height,
        x - radius,
        y,
        x + radius,
        y,
        line_width,
        color,
    );
    draw_rgb_line_fine(
        pixels,
        width,
        height,
        x,
        y - radius,
        x,
        y + radius,
        line_width,
        color,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_rgb_arrow_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    line_width: usize,
    color: [u8; 3],
) {
    draw_rgb_line_fine(pixels, width, height, x0, y0, x1, y1, line_width, color);
    let angle = (y1 - y0).atan2(x1 - x0);
    let head = 5.0 + line_width as f64;
    for offset in [150.0_f64.to_radians(), -150.0_f64.to_radians()] {
        draw_rgb_line_fine(
            pixels,
            width,
            height,
            x1,
            y1,
            x1 + (angle + offset).cos() * head,
            y1 + (angle + offset).sin() * head,
            line_width,
            color,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_rgb_line_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    line_width: usize,
    color: [u8; 3],
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    let radius = (line_width as isize - 1) / 2;
    for step in 0..=steps.max(1) {
        let fraction = step as f64 / steps.max(1) as f64;
        let x = (x0 + (x1 - x0) * fraction).round() as isize;
        let y = (y0 + (y1 - y0) * fraction).round() as isize;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                set_rgb(pixels, width, height, x + dx, y + dy, color);
            }
        }
    }
}

fn set_rgb(pixels: &mut [u8], width: usize, height: usize, x: isize, y: isize, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
        let index = (y as usize * width + x as usize) * 3;
        pixels[index..index + 3].copy_from_slice(&color);
    }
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

pub(super) fn paste_rgb_tile(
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

pub(super) fn save_rgb_png(
    path: &Path,
    width: usize,
    height: usize,
    pixels: &[u8],
) -> AppResult<()> {
    image::save_buffer(
        path,
        pixels,
        width as u32,
        height as u32,
        image::ColorType::Rgb8,
    )?;
    Ok(())
}

fn gray_to_rgb(pixels: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(pixels.len() * 3);
    for value in pixels {
        rgb.extend([*value, *value, *value]);
    }
    rgb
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

fn clamp_visual(value: f64) -> u8 {
    if value <= 0.0 {
        0
    } else if value >= 255.0 {
        255
    } else {
        (value + 0.5) as u8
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
