use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use finger_bio_core::{
    MetaFeatureKind, MetaFeatureMap, MosaicEdge, SimilarityTransform, clamp_u8,
    sample_bilinear_checked,
};

use super::*;
use crate::image_output::{save_rgb_png, save_rgba_png};

const META_FEATURE_LAYER_SCALE: usize = 4;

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
        let component_dir = overlay_dir.join(format!("component-{component:03}"));
        fs::create_dir_all(&component_dir)?;
        for &frame in &component_frames {
            let pose = poses[frame].unwrap_or(SimilarityTransform::IDENTITY);
            let inverse = pose.inverse();
            let layer_width = width * META_FEATURE_LAYER_SCALE;
            let layer_height = height * META_FEATURE_LAYER_SCALE;
            let mut layer = vec![0_u8; layer_width * layer_height * 4];
            for y in 0..layer_height {
                for x in 0..layer_width {
                    let global_x =
                        (x as f64 + 0.5) / META_FEATURE_LAYER_SCALE as f64 + min_x - padding;
                    let global_y =
                        (y as f64 + 0.5) / META_FEATURE_LAYER_SCALE as f64 + min_y - padding;
                    let (source_x, source_y) = inverse.transform_point(global_x, global_y);
                    let Some(value) =
                        sample_bilinear_checked(&frames[frame].raw, source_x - 0.5, source_y - 0.5)
                    else {
                        continue;
                    };
                    let index = (y * layer_width + x) * 4;
                    layer[index..index + 3].fill(clamp_u8(value));
                    layer[index + 3] = 255;
                }
            }
            save_rgba_png(
                &component_dir.join(format!("frame-{:03}.png", frame + 1)),
                layer_width,
                layer_height,
                &layer,
            )?;
        }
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
        for &frame in &component_frames {
            let frame_observations = observations
                .iter()
                .copied()
                .filter(|observation| observation.frame == frame)
                .collect::<Vec<_>>();
            let mut frame_annotations =
                topology_observation_annotations(&frame_observations, min_x, min_y, padding);
            let pose = poses[frame].unwrap_or(SimilarityTransform::IDENTITY);
            for vector in ridge_course_vectors(&frames[frame]) {
                let (global_x, global_y) = pose.transform_point(vector.x, vector.y);
                let x = global_x - min_x + padding;
                let y = global_y - min_y + padding;
                let angle = vector.angle + pose.angle;
                frame_annotations.push(GalleryAnnotation::Line {
                    x0: x,
                    y0: y,
                    x1: x + 5.0 * angle.cos(),
                    y1: y + 5.0 * angle.sin(),
                    color: crate::frames::visuals::palette::RIDGE_COURSE,
                    width: 1,
                });
            }
            write_annotation_svg(
                &component_dir.join(format!("topology-frame-{:03}.svg", frame + 1)),
                width,
                height,
                &frame_annotations,
            )?;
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
        write_annotation_svg(
            &component_dir.join("merged-topology.svg"),
            width,
            height,
            &combined_annotations,
        )?;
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
            &component_dir.join("descriptors.png"),
            rendered_width,
            rendered_height,
            &pixels,
        )?;
        let (rendered_width, rendered_height, pixels) = render_gallery_tile(&topology_tile, 4);
        save_rgb_png(
            &component_dir.join("topology.png"),
            rendered_width,
            rendered_height,
            &pixels,
        )?;
        let (rendered_width, rendered_height, pixels) = render_gallery_tile(&combined_tile, 4);
        save_rgb_png(
            &component_dir.join("meta-features.png"),
            rendered_width,
            rendered_height,
            &pixels,
        )?;
    }
    let mut index = String::from(
        "# Meta-feature overlays\n\n[Open the interactive layer viewer](index.html) to reorder frames and bring any frame to the top.\n\n<span style=\"color: rgb(255, 196, 64);\">■</span> descriptor keypoint<br><span style=\"color: rgb(244, 63, 94);\">■</span> bifurcation<br><span style=\"color: rgb(251, 146, 60);\">■</span> spur<br><span style=\"color: rgb(74, 222, 128);\">■</span> gap<br><span style=\"color: rgb(34, 211, 238);\">■</span> ordinary endpoint<br><span style=\"color: rgb(96, 165, 250);\">■</span> border-truncated endpoint<br><span style=\"color: rgb(232, 121, 249);\">■</span> uncertainty-truncated endpoint<br><span style=\"color: rgb(16, 185, 129);\">■</span> ridge course vector\n\nLines show transformed orientation.\n\n",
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
            "### Descriptor keypoints\n\n![component {component:03} descriptors](component-{component:03}/descriptors.png)\n\n"
        ));
        index.push_str(&format!(
            "### Topology and ridge courses\n\n![component {component:03} topology](component-{component:03}/topology.png)\n\n"
        ));
        index.push_str(&format!(
            "### Merged topology features and ridge courses\n\n![component {component:03} merged features](component-{component:03}/meta-features.png)\n\n"
        ));
    }
    fs::write(overlay_dir.join("index.md"), index)?;
    write_meta_feature_html(&overlay_dir, map)?;
    Ok(())
}

fn write_meta_feature_html(overlay_dir: &Path, map: &MetaFeatureMap) -> AppResult<()> {
    let mut components = BTreeMap::<usize, std::collections::BTreeSet<usize>>::new();
    for observation in &map.observations {
        components
            .entry(observation.component)
            .or_default()
            .insert(observation.frame);
    }
    let mut html = String::from(
        r###"<!doctype html>
<meta charset="utf-8">
<title>Meta-feature layers</title>
<style>
body { background:#111827; color:#e5e7eb; font:14px sans-serif; margin:24px; }
h1,h2 { color:#f9fafb; }
.cluster { margin:28px 0 48px; }
.viewer { position:relative; width:min(90vw, 900px); margin:12px 0; background:#fff; overflow:hidden; }
.viewer::before { content:""; display:block; padding-top:var(--aspect); }
.layout { display:flex; gap:18px; align-items:flex-start; }
.viewer { flex:1; min-width:0; }
.layer { position:absolute; inset:0; width:100%; height:100%; object-fit:fill; image-rendering:pixelated; }
.merged-layer { z-index:10000; pointer-events:none; }
.layer-list { width:260px; display:flex; flex-direction:column; gap:4px; }
.topology-toggle { margin-bottom:6px; width:100%; }
.layer-row { display:grid; grid-template-columns:46px 28px 1fr 92px; gap:6px; align-items:center; background:#1f2937; border:1px solid #4b5563; border-radius:4px; padding:5px; }
.layer-move { display:flex; gap:2px; }
.layer-move button { padding:1px 4px; line-height:1; }
.layer-row.dragging { opacity:.45; }
.layer-row input[type=range] { width:92px; }
button, label { background:#374151; color:#f9fafb; border:1px solid #6b7280; border-radius:4px; padding:5px 8px; }
.legend { color:#cbd5e1; margin:8px 0; }
</style>
<h1>Meta-feature layers</h1>
<p>Drag rows to reorder layers. Higher rows are rendered on top. Each row controls visibility and opacity.</p>
"###,
    );
    for (component, frames) in components {
        let id = format!("cluster-{component:03}");
        writeln!(html, "<section class=\"cluster\" id=\"{id}\">").unwrap();
        writeln!(html, "<h2>Component {component:03}</h2>").unwrap();
        writeln!(
            html,
            "<div class=\"legend\">Frames: {}</div>",
            frames
                .iter()
                .map(|frame| frame_name(*frame))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .unwrap();
        html.push_str(
            "<div class=\"layout\"><div class=\"viewer\" data-viewer style=\"--aspect:100%\">\n",
        );
        for frame in &frames {
            writeln!(html, "<img class=\"layer frame-layer\" data-frame=\"{frame}\" src=\"component-{component:03}/frame-{:03}.png\" style=\"z-index:0;opacity:1\" alt=\"frame {}\"><img class=\"layer topology-layer\" data-frame=\"{frame}\" src=\"component-{component:03}/topology-frame-{:03}.svg\" style=\"z-index:1\" alt=\"topology frame {}\">", frame + 1, frame + 1, frame + 1, frame + 1).unwrap();
        }
        writeln!(html, "<img class=\"layer merged-layer\" src=\"component-{component:03}/merged-topology.svg\" alt=\"merged meta-features\">").unwrap();
        html.push_str("</div><div class=\"layer-list\"><button type=\"button\" class=\"topology-toggle\" data-topology-toggle>show merged meta-features</button><div data-layer-list>\n");
        for frame in &frames {
            writeln!(html, "<div class=\"layer-row\" data-row=\"{frame}\"><span class=\"layer-move\"><button type=\"button\" data-up=\"{frame}\" title=\"raise layer\">▲</button><button type=\"button\" data-down=\"{frame}\" title=\"lower layer\">▼</button></span><input type=\"checkbox\" data-toggle=\"{frame}\" checked title=\"show layer\"><span>frame {:03}</span><input type=\"range\" min=\"0\" max=\"1\" step=\"0.05\" value=\"1\" data-opacity=\"{frame}\" title=\"opacity\"></div>", frame + 1).unwrap();
        }
        html.push_str("</div></div></div></section>\n");
    }
    html.push_str(
        r###"<script>
for (const section of document.querySelectorAll('.cluster')) {
  const viewer = section.querySelector('[data-viewer]');
  const list = section.querySelector('[data-layer-list]');
  const rows = () => [...list.querySelectorAll('[data-row]')];
  let order = rows().map(x => x.dataset.row);
  const render = () => order.forEach((frame, i) => viewer.querySelectorAll(`[data-frame="${frame}"]`).forEach(x => x.style.zIndex = (order.length - i) * 2 + (x.classList.contains('topology-layer') ? 1 : 0)));
  const topologyToggle = section.querySelector('[data-topology-toggle]');
  let mergedVisible = false;
  topologyToggle.addEventListener('click', () => {
    mergedVisible = !mergedVisible;
    viewer.querySelectorAll('.topology-layer').forEach(x => {
      const box = section.querySelector(`[data-toggle="${x.dataset.frame}"]`);
      x.style.display = mergedVisible || (box && !box.checked) ? 'none' : '';
    });
    viewer.querySelectorAll('.merged-layer').forEach(x => x.style.display = mergedVisible ? '' : 'none');
    topologyToggle.textContent = mergedVisible ? 'show frame topology' : 'show merged meta-features';
  });
  viewer.querySelectorAll('.merged-layer').forEach(x => x.style.display = 'none');
  const move = (frame, delta) => { const row = list.querySelector(`[data-row="${frame}"]`); const target = delta < 0 ? row.previousElementSibling : row.nextElementSibling; if (!row || !target) return; if (delta < 0) list.insertBefore(row, target); else list.insertBefore(target, row); order = rows().map(x => x.dataset.row); render(); };
  section.querySelectorAll('[data-up]').forEach(button => button.addEventListener('click', () => move(button.dataset.up, -1)));
  section.querySelectorAll('[data-down]').forEach(button => button.addEventListener('click', () => move(button.dataset.down, 1)));
  section.querySelectorAll('[data-toggle]').forEach(box => box.addEventListener('change', () => viewer.querySelectorAll(`[data-frame="${box.dataset.toggle}"]`).forEach(x => x.style.display = box.checked ? '' : 'none')));
  section.querySelectorAll('[data-opacity]').forEach(slider => slider.addEventListener('input', event => viewer.querySelectorAll(`[data-frame="${slider.dataset.opacity}"]`).forEach(x => x.style.opacity = event.target.value)));
  const first = viewer.querySelector('.frame-layer');
  first.addEventListener('load', () => { viewer.style.setProperty('--aspect', `${first.naturalHeight / first.naturalWidth * 100}%`); });
  render();
}
</script>
"###,
    );
    fs::write(overlay_dir.join("index.html"), html)?;
    Ok(())
}

fn write_annotation_svg(
    path: &Path,
    width: usize,
    height: usize,
    annotations: &[GalleryAnnotation],
) -> AppResult<()> {
    const SCALE: f64 = 4.0;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" preserveAspectRatio=\"none\"><g fill=\"none\">",
        width as f64 * SCALE,
        height as f64 * SCALE
    );
    for annotation in annotations {
        write_annotation_svg_element(&mut svg, annotation, SCALE);
    }
    svg.push_str("</g></svg>\n");
    fs::write(path, svg)?;
    Ok(())
}

fn write_annotation_svg_element(svg: &mut String, annotation: &GalleryAnnotation, scale: f64) {
    let color = |c: [u8; 3]| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
    let line = |svg: &mut String, x0: f64, y0: f64, x1: f64, y1: f64, c: [u8; 3], width: usize| {
        let map = |value: f64| (value + 0.5) * scale;
        writeln!(svg, "<line x1=\"{:.3}\" y1=\"{:.3}\" x2=\"{:.3}\" y2=\"{:.3}\" stroke=\"{}\" stroke-width=\"{width}\" stroke-linecap=\"round\"/>", map(x0), map(y0), map(x1), map(y1), color(c)).unwrap();
    };
    match *annotation {
        GalleryAnnotation::Line {
            x0,
            y0,
            x1,
            y1,
            color: c,
            width,
        } => line(svg, x0, y0, x1, y1, c, width),
        GalleryAnnotation::Arrow {
            x0,
            y0,
            x1,
            y1,
            color: c,
            width,
        } => {
            line(svg, x0, y0, x1, y1, c, width);
            let angle = (y1 - y0).atan2(x1 - x0);
            let head = (5.0 + width as f64) * 0.5;
            for offset in [150.0_f64.to_radians(), -150.0_f64.to_radians()] {
                line(
                    svg,
                    x1,
                    y1,
                    x1 + (angle + offset).cos() * head,
                    y1 + (angle + offset).sin() * head,
                    c,
                    width,
                );
            }
        }
        GalleryAnnotation::Cross {
            x,
            y,
            color: c,
            radius,
            width,
        } => {
            line(svg, x - radius, y, x + radius, y, c, width);
            line(svg, x, y - radius, x, y + radius, c, width);
        }
        GalleryAnnotation::Circle {
            x,
            y,
            radius,
            color: c,
            width,
        } => {
            writeln!(svg, "<circle cx=\"{:.3}\" cy=\"{:.3}\" r=\"{radius:.3}\" stroke=\"{}\" stroke-width=\"{width}\"/>", (x + 0.5) * scale, (y + 0.5) * scale, color(c)).unwrap();
        }
        GalleryAnnotation::ScaledCircle {
            x,
            y,
            radius,
            color: c,
            width,
        } => {
            writeln!(svg, "<circle cx=\"{:.3}\" cy=\"{:.3}\" r=\"{:.3}\" stroke=\"{}\" stroke-width=\"{width}\"/>", (x + 0.5) * scale, (y + 0.5) * scale, radius * scale, color(c)).unwrap();
        }
        GalleryAnnotation::FilledCircle {
            x,
            y,
            radius,
            color: c,
        } => {
            writeln!(
                svg,
                "<circle cx=\"{:.3}\" cy=\"{:.3}\" r=\"{:.3}\" fill=\"{}\"/>",
                (x + 0.5) * scale,
                (y + 0.5) * scale,
                radius,
                color(c)
            )
            .unwrap();
        }
    }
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
