use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use finger_bio_core::{MetaFeatureKind, MetaFeatureMap, MosaicEdge, SimilarityTransform};

use super::*;
use crate::image_output::save_rgb_png;

pub(in crate::frames) fn write_frame_meta_feature_map_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
    topology_feature_source: TopologyFeatureSource,
) -> AppResult<()> {
    let topology = match topology_feature_source {
        TopologyFeatureSource::Legacy => frames
            .iter()
            .map(|frame| frame.topology.clone())
            .collect::<Vec<_>>(),
        TopologyFeatureSource::RidgeMap => frames
            .iter()
            .map(|frame| frame.ridgemap_topology.clone())
            .collect::<Vec<_>>(),
    };
    let endpoints = match topology_feature_source {
        TopologyFeatureSource::Legacy => frames
            .iter()
            .map(|frame| frame.topology_endpoints.clone())
            .collect::<Vec<_>>(),
        TopologyFeatureSource::RidgeMap => frames
            .iter()
            .map(|frame| frame.ridgemap_endpoints.clone())
            .collect::<Vec<_>>(),
    };
    let map = MetaFeatureMap::from_accepted_components(
        &frames
            .iter()
            .map(|frame| frame.features.clone())
            .collect::<Vec<_>>(),
        &topology,
        &endpoints,
        poses,
        edges,
    );
    let mut writer = csv::Writer::from_path(output_dir.join("meta-feature-map.csv"))?;
    writer.write_record([
        "component",
        "frame",
        "source_index",
        "kind",
        "x",
        "y",
        "angle_deg",
        "confidence",
        "topology_kind",
        "endpoint_class",
        "directions_deg",
        "descriptor_hex",
    ])?;
    for observation in &map.observations {
        writer.write_record([
            observation.component.to_string(),
            observation.frame.to_string(),
            observation.source_index.to_string(),
            observation.kind.name().to_owned(),
            format!("{:.3}", observation.x),
            format!("{:.3}", observation.y),
            observation
                .angle
                .map_or_else(String::new, |angle| format!("{:.3}", angle.to_degrees())),
            format!("{:.4}", observation.confidence),
            observation.topology_kind.unwrap_or("").to_owned(),
            observation.endpoint_class.unwrap_or("").to_owned(),
            observation
                .directions
                .iter()
                .map(|angle| format!("{:.3}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";"),
            observation
                .descriptor
                .as_ref()
                .map_or_else(String::new, finger_bio_core::BinaryDescriptor::to_hex),
        ])?;
    }
    writer.flush()?;
    let mut cluster_writer = csv::Writer::from_path(output_dir.join("meta-feature-clusters.csv"))?;
    cluster_writer.write_record([
        "component",
        "cluster_id",
        "kind",
        "x",
        "y",
        "angle_deg",
        "confidence",
        "observation_count",
        "frame_count",
        "frames",
        "topology_kind",
        "endpoint_class",
    ])?;
    for cluster in map.clusters(4.0, 64) {
        cluster_writer.write_record([
            cluster.component.to_string(),
            cluster.cluster_id.to_string(),
            cluster.kind.name().to_owned(),
            format!("{:.3}", cluster.x),
            format!("{:.3}", cluster.y),
            cluster
                .angle
                .map_or_else(String::new, |angle| format!("{:.3}", angle.to_degrees())),
            format!("{:.4}", cluster.confidence),
            cluster.observation_count.to_string(),
            cluster.frame_count.to_string(),
            cluster
                .frames
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(";"),
            cluster.topology_kind.unwrap_or("").to_owned(),
            cluster.endpoint_class.unwrap_or("").to_owned(),
        ])?;
    }
    cluster_writer.flush()?;
    write_meta_feature_overlays(output_dir, frames, poses, &map)?;
    Ok(())
}

fn write_meta_feature_overlays(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    map: &MetaFeatureMap,
) -> AppResult<()> {
    let overlay_dir = output_dir.join("meta-features");
    fs::create_dir_all(&overlay_dir)?;
    let mut by_component: BTreeMap<usize, Vec<&finger_bio_core::MetaFeatureObservation>> =
        BTreeMap::new();
    for observation in &map.observations {
        by_component
            .entry(observation.component)
            .or_default()
            .push(observation);
    }
    for (component, observations) in by_component {
        let component_frames = observations
            .iter()
            .map(|observation| observation.frame)
            .collect::<std::collections::BTreeSet<_>>();
        let corners = component_frames.iter().flat_map(|&frame| {
            let pose = poses[frame].unwrap_or(SimilarityTransform::IDENTITY);
            [
                pose.transform_point(0.0, 0.0),
                pose.transform_point(frames[frame].raw.width() as f64, 0.0),
                pose.transform_point(0.0, frames[frame].raw.height() as f64),
                pose.transform_point(
                    frames[frame].raw.width() as f64,
                    frames[frame].raw.height() as f64,
                ),
            ]
        });
        let corner_list = corners.collect::<Vec<_>>();
        let min_x = corner_list
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::INFINITY, f64::min);
        let max_x = corner_list
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = corner_list
            .iter()
            .map(|(_, y)| *y)
            .fold(f64::INFINITY, f64::min);
        let max_y = corner_list
            .iter()
            .map(|(_, y)| *y)
            .fold(f64::NEG_INFINITY, f64::max);
        let padding = 12.0;
        let width = (max_x - min_x + padding * 2.0).ceil().max(1.0) as usize;
        let height = (max_y - min_y + padding * 2.0).ceil().max(1.0) as usize;
        let mut background = vec![255; width * height * 3];
        for &frame in &component_frames {
            let pose = poses[frame].unwrap_or(SimilarityTransform::IDENTITY);
            let image = &frames[frame].raw;
            let rotated = rotate(image, pose.angle.to_degrees());
            let offset_x = (pose.tx - min_x + padding).round() as isize;
            let offset_y = (pose.ty - min_y + padding).round() as isize;
            for y in 0..image.height() {
                for x in 0..image.width() {
                    let Some(value) = rotated[y * image.width() + x] else {
                        continue;
                    };
                    let canvas_x = offset_x + x as isize;
                    let canvas_y = offset_y + y as isize;
                    if canvas_x < 0
                        || canvas_y < 0
                        || canvas_x >= width as isize
                        || canvas_y >= height as isize
                    {
                        continue;
                    }
                    let index = (canvas_y as usize * width + canvas_x as usize) * 3;
                    background[index..index + 3].fill(value);
                }
            }
        }
        let annotations_for = |kind: MetaFeatureKind| {
            observations
                .iter()
                .filter(move |observation| observation.kind == kind)
                .flat_map(|observation| {
                    let x = observation.x - min_x + padding;
                    let y = observation.y - min_y + padding;
                    let color = crate::frames::visuals::palette::KEYPOINT;
                    let radius = 1.5;
                    let mut items = vec![GalleryAnnotation::FilledCircle {
                        x,
                        y,
                        radius,
                        color,
                    }];
                    let directions = observation.angle.into_iter().collect::<Vec<_>>();
                    for angle in directions {
                        items.push(GalleryAnnotation::Line {
                            x0: x,
                            y0: y,
                            x1: x + 4.0 * angle.cos(),
                            y1: y + 4.0 * angle.sin(),
                            color,
                            width: 1,
                        });
                    }
                    items
                })
                .collect::<Vec<_>>()
        };
        let descriptor_annotations = annotations_for(MetaFeatureKind::Descriptor);
        let mut topology_overlay_annotations =
            topology_observation_annotations(&observations, min_x, min_y, padding);
        let mut ridge_course_annotations = Vec::new();
        for &frame in &component_frames {
            let pose = poses[frame].unwrap_or(SimilarityTransform::IDENTITY);
            for vector in ridge_course_vectors(&frames[frame]) {
                let (global_x, global_y) = pose.transform_point(vector.x, vector.y);
                let x = global_x - min_x + padding;
                let y = global_y - min_y + padding;
                let angle = vector.angle + pose.angle;
                let annotation = GalleryAnnotation::Line {
                    x0: x,
                    y0: y,
                    x1: x + 5.0 * angle.cos(),
                    y1: y + 5.0 * angle.sin(),
                    color: crate::frames::visuals::palette::RIDGE_COURSE,
                    width: 1,
                };
                topology_overlay_annotations.push(annotation.clone());
                ridge_course_annotations.push(annotation);
            }
        }
        let descriptor_tile = GalleryTile {
            caption: "Meta-feature descriptors",
            width,
            height,
            pixels: background,
            annotations: descriptor_annotations,
            legend: vec![LegendEntry::new(
                crate::frames::visuals::palette::KEYPOINT,
                "descriptor",
            )],
        };
        let topology_tile = GalleryTile {
            caption: "Meta-feature topology",
            width,
            height,
            pixels: descriptor_tile.pixels.clone(),
            annotations: topology_overlay_annotations,
            legend: vec![
                LegendEntry::new(crate::frames::visuals::palette::BIFURCATION, "topology"),
                LegendEntry::new(crate::frames::visuals::palette::ENDING, "endpoint"),
                LegendEntry::new(
                    crate::frames::visuals::palette::RIDGE_COURSE,
                    "ridge course vector",
                ),
            ],
        };
        let mut combined_annotations = ridge_course_annotations;
        let mut merged_events = Vec::new();
        let mut merged_endpoints = Vec::new();
        for cluster in map.clusters(4.0, 64).into_iter().filter(|cluster| {
            cluster.component == component && cluster.kind != MetaFeatureKind::Descriptor
        }) {
            if cluster.kind == MetaFeatureKind::Topology {
                merged_events.push(RidgeTopologyEvent {
                    kind: match cluster.topology_kind {
                        Some("bifurcation") => RidgeTopologyKind::Bifurcation,
                        Some("spur") => RidgeTopologyKind::Spur,
                        Some("gap") => RidgeTopologyKind::Gap,
                        _ => RidgeTopologyKind::Ending,
                    },
                    x: cluster.x - min_x + padding,
                    y: cluster.y - min_y + padding,
                    other_x: None,
                    other_y: None,
                    confidence: cluster.confidence,
                    boundary_distance: 0.0,
                    directions: cluster.directions.clone(),
                    gap_length: None,
                });
            } else {
                merged_endpoints.push(RidgeTopologyEndpoint {
                    x: cluster.x - min_x + padding,
                    y: cluster.y - min_y + padding,
                    outward_direction: cluster.angle.unwrap_or(0.0),
                    confidence: cluster.confidence,
                    class: match cluster.endpoint_class {
                        Some("uncertainty_truncated") => RidgeEndpointClass::UncertaintyTruncated,
                        _ => RidgeEndpointClass::Ordinary,
                    },
                });
            }
        }
        combined_annotations.extend(topology_annotations(&merged_events));
        combined_annotations.extend(endpoint_annotations(&merged_endpoints));
        let combined_tile = GalleryTile {
            caption: "Meta-feature map",
            width,
            height,
            pixels: descriptor_tile.pixels.clone(),
            annotations: combined_annotations,
            legend: vec![
                LegendEntry::new(
                    crate::frames::visuals::palette::BIFURCATION,
                    "merged topology",
                ),
                LegendEntry::new(crate::frames::visuals::palette::ENDING, "endpoint"),
                LegendEntry::new(
                    crate::frames::visuals::palette::RIDGE_COURSE,
                    "ridge course vector",
                ),
            ],
        };
        let (rendered_width, rendered_height, pixels) = render_gallery_tile(&descriptor_tile, 4);
        save_rgb_png(
            &overlay_dir.join(format!("component-{component:03}-descriptors.png")),
            rendered_width,
            rendered_height,
            &pixels,
        )?;
        let (rendered_width, rendered_height, pixels) = render_gallery_tile(&topology_tile, 4);
        save_rgb_png(
            &overlay_dir.join(format!("component-{component:03}-topology.png")),
            rendered_width,
            rendered_height,
            &pixels,
        )?;
        let (rendered_width, rendered_height, pixels) = render_gallery_tile(&combined_tile, 4);
        save_rgb_png(
            &overlay_dir.join(format!("component-{component:03}-meta-features.png")),
            rendered_width,
            rendered_height,
            &pixels,
        )?;
    }
    let mut index = String::from(
        "# Meta-feature overlays\n\n<span style=\"color: rgb(255, 196, 64);\">■</span> descriptor keypoint<br><span style=\"color: rgb(244, 63, 94);\">■</span> bifurcation<br><span style=\"color: rgb(251, 146, 60);\">■</span> spur<br><span style=\"color: rgb(74, 222, 128);\">■</span> gap<br><span style=\"color: rgb(34, 211, 238);\">■</span> ordinary endpoint<br><span style=\"color: rgb(96, 165, 250);\">■</span> border-truncated endpoint<br><span style=\"color: rgb(232, 121, 249);\">■</span> uncertainty-truncated endpoint<br><span style=\"color: rgb(16, 185, 129);\">■</span> ridge course vector\n\nLines show transformed orientation.\n\n",
    );
    let mut component_frames = BTreeMap::<usize, std::collections::BTreeSet<usize>>::new();
    for observation in &map.observations {
        component_frames
            .entry(observation.component)
            .or_default()
            .insert(observation.frame);
    }
    for (component, frames_in_component) in component_frames {
        index.push_str(&format!("## Component {component:03}\n\n"));
        index.push_str("Patches: ");
        index.push_str(
            &frames_in_component
                .iter()
                .map(|frame| frame_name(*frame))
                .collect::<Vec<_>>()
                .join(", "),
        );
        index.push_str("\n\n");
        index.push_str(&format!(
            "### Descriptor keypoints\n\n![component {component:03} descriptors](component-{component:03}-descriptors.png)\n\n"
        ));
        index.push_str(&format!(
            "### Topology and ridge courses\n\n![component {component:03} topology](component-{component:03}-topology.png)\n\n"
        ));
        index.push_str(&format!(
            "### Merged topology features and ridge courses\n\n![component {component:03} merged features](component-{component:03}-meta-features.png)\n\n"
        ));
    }
    fs::write(overlay_dir.join("index.md"), index)?;
    Ok(())
}

fn topology_observation_annotations(
    observations: &[&finger_bio_core::MetaFeatureObservation],
    min_x: f64,
    min_y: f64,
    padding: f64,
) -> Vec<GalleryAnnotation> {
    let events = observations
        .iter()
        .filter(|observation| observation.kind == MetaFeatureKind::Topology)
        .map(|observation| RidgeTopologyEvent {
            kind: match observation.topology_kind {
                Some("bifurcation") => RidgeTopologyKind::Bifurcation,
                Some("spur") => RidgeTopologyKind::Spur,
                Some("gap") => RidgeTopologyKind::Gap,
                _ => RidgeTopologyKind::Ending,
            },
            x: observation.x - min_x + padding,
            y: observation.y - min_y + padding,
            other_x: None,
            other_y: None,
            confidence: observation.confidence,
            boundary_distance: 0.0,
            directions: observation.directions.clone(),
            gap_length: None,
        })
        .collect::<Vec<_>>();
    let endpoints = observations
        .iter()
        .filter(|observation| observation.kind == MetaFeatureKind::Endpoint)
        .map(|observation| RidgeTopologyEndpoint {
            x: observation.x - min_x + padding,
            y: observation.y - min_y + padding,
            outward_direction: observation.angle.unwrap_or(0.0),
            confidence: observation.confidence,
            class: match observation.endpoint_class {
                Some("border_truncated") => RidgeEndpointClass::BorderTruncated,
                Some("uncertainty_truncated") => RidgeEndpointClass::UncertaintyTruncated,
                _ => RidgeEndpointClass::Ordinary,
            },
        })
        .collect::<Vec<_>>();
    let mut annotations = topology_annotations(&events);
    annotations.extend(endpoint_annotations(&endpoints));
    annotations
}
