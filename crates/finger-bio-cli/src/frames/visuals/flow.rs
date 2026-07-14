use std::fs;
use std::path::Path;

use crate::image_output::save_rgb_png;

use super::*;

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

pub(super) fn write_frame_flow_png(
    output: &Path,
    name: &str,
    tiles: &[GalleryTile],
) -> AppResult<String> {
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
            id: "topology_binary_cleaned",
            caption: "Topology binary cleaned",
            x: 716,
            y: 140,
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
            y: 380,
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
            caption: "Topology skeleton",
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
            from: "topology_binary",
            to: "topology_binary_cleaned",
        },
        FlowEdgeSpec {
            from: "topology_uncertainty",
            to: "topology_evidence",
        },
        FlowEdgeSpec {
            from: "topology_binary_cleaned",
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
            "topology_binary_cleaned" => 18.0,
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
