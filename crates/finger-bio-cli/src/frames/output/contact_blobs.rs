use super::*;
use crate::common::{CONTACT_BLOB_MAX_PER_MASK, CONTACT_BLOB_MIN_AREA};
use std::collections::VecDeque;

const CONTACT_BLOB_STABLE_MAX_CENTROID_ERROR: f64 = 4.0;
const CONTACT_BLOB_STABLE_MAX_ANCHOR_ERROR: f64 = 5.0;
const CONTACT_BLOB_STABLE_MAX_RELATIVE_ERROR: f64 = 4.0;
const CONTACT_BLOB_STABLE_MAX_ORIENTATION_ERROR: f64 = 45.0_f64.to_radians();
const CONTACT_BLOB_ANCHOR_SUPPORT_WEIGHT: f64 = 0.50;

const CONTACT_MASKS: [ContactMaskSpec; 2] = [
    ContactMaskSpec::new("contact-peak-95th", ContactMaskKind::Peak, 0.95),
    ContactMaskSpec::new("contact-low-95th", ContactMaskKind::Low, 0.95),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ContactMaskKind {
    Peak,
    Low,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ContactMaskSpec {
    name: &'static str,
    kind: ContactMaskKind,
    percentile: f64,
}

impl ContactMaskSpec {
    const fn new(name: &'static str, kind: ContactMaskKind, percentile: f64) -> Self {
        Self {
            name,
            kind,
            percentile,
        }
    }

    fn threshold_percentile(self) -> f64 {
        match self.kind {
            ContactMaskKind::Peak => self.percentile,
            ContactMaskKind::Low => 1.0 - self.percentile,
        }
    }

    fn selects(self, value: u8, threshold: u8) -> bool {
        match self.kind {
            ContactMaskKind::Peak => value >= threshold,
            ContactMaskKind::Low => value <= threshold,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ContactBlob {
    frame_index: usize,
    mask: ContactMaskSpec,
    blob_index: usize,
    area: usize,
    centroid_x: f64,
    centroid_y: f64,
    nearest_anchor: Option<ContactTopologyAnchor>,
    anchor_dx: f64,
    anchor_dy: f64,
    anchor_distance: f64,
    anchor_bearing: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct ContactTopologyAnchor {
    index: usize,
    source: &'static str,
    kind: &'static str,
    x: f64,
    y: f64,
    distance: f64,
    direction: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::frames) struct ContactBlobSupportSummary {
    pub(in crate::frames) matches: usize,
    pub(in crate::frames) weighted_support: f64,
    pub(in crate::frames) mean_centroid_error: f64,
    pub(in crate::frames) mean_anchor_error: f64,
    pub(in crate::frames) mean_relative_error: f64,
    pub(in crate::frames) mean_orientation_error_degrees: f64,
    pub(in crate::frames) mean_area_ratio: f64,
}

pub(in crate::frames) fn contact_blob_support_promotable(
    summary: &ContactBlobSupportSummary,
) -> bool {
    summary.matches >= 3
        && summary.weighted_support >= 1.20
        && summary.mean_centroid_error.is_finite()
        && summary.mean_centroid_error <= 2.50
}

#[derive(Clone, Debug, PartialEq)]
struct ContactBlobMatch {
    first: usize,
    second: usize,
    centroid_error: f64,
    anchor_error: Option<f64>,
    relative_vector_error: Option<f64>,
    orientation_error: Option<f64>,
    area_ratio: f64,
    score: f64,
}

pub(in crate::frames) fn write_frame_contact_blob_csvs(
    output_dir: &Path,
    frames: &[FrameInput],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let blobs_by_frame = frames
        .iter()
        .enumerate()
        .map(|(frame_index, frame)| contact_blobs_for_frame(frame_index, frame))
        .collect::<Vec<_>>();
    write_contact_blob_descriptors_csv(output_dir, &blobs_by_frame)?;
    write_contact_blob_stability_csv(output_dir, &blobs_by_frame, edges)?;
    Ok(())
}

pub(in crate::frames) fn contact_blob_support_summary(
    frames: &[FrameInput],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
) -> ContactBlobSupportSummary {
    let first_blobs = contact_blobs_for_frame(first, &frames[first]);
    let second_blobs = contact_blobs_for_frame(second, &frames[second]);
    summarize_contact_blob_matches(&contact_blob_matches(
        &first_blobs,
        &second_blobs,
        transform,
    ))
}

fn write_contact_blob_descriptors_csv(
    output_dir: &Path,
    blobs_by_frame: &[Vec<ContactBlob>],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("contact-blobs.csv"))?;
    writer.write_record([
        "frame",
        "mask",
        "blob_index",
        "area_px",
        "centroid_x",
        "centroid_y",
        "nearest_topology_anchor_index",
        "nearest_topology_anchor_source",
        "nearest_topology_anchor_kind",
        "nearest_topology_anchor_distance",
        "nearest_topology_anchor_direction_deg",
        "anchor_relative_dx",
        "anchor_relative_dy",
        "anchor_relative_distance",
        "anchor_relative_bearing_deg",
    ])?;
    for blobs in blobs_by_frame {
        for blob in blobs {
            let (
                anchor_index,
                anchor_source,
                anchor_kind,
                anchor_distance,
                anchor_direction,
                anchor_dx,
                anchor_dy,
                anchor_relative_distance,
                anchor_bearing,
            ) = blob.nearest_anchor.as_ref().map_or_else(
                || {
                    (
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                    )
                },
                |anchor| {
                    (
                        anchor.index.to_string(),
                        anchor.source.to_owned(),
                        anchor.kind.to_owned(),
                        format!("{:.2}", anchor.distance),
                        format!("{:.1}", anchor.direction.to_degrees()),
                        format!("{:.2}", blob.anchor_dx),
                        format!("{:.2}", blob.anchor_dy),
                        format!("{:.2}", blob.anchor_distance),
                        format!("{:.1}", blob.anchor_bearing.to_degrees()),
                    )
                },
            );
            writer.write_record([
                frame_name(blob.frame_index),
                blob.mask.name.to_owned(),
                blob.blob_index.to_string(),
                blob.area.to_string(),
                format!("{:.2}", blob.centroid_x),
                format!("{:.2}", blob.centroid_y),
                anchor_index,
                anchor_source,
                anchor_kind,
                anchor_distance,
                anchor_direction,
                anchor_dx,
                anchor_dy,
                anchor_relative_distance,
                anchor_bearing,
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn write_contact_blob_stability_csv(
    output_dir: &Path,
    blobs_by_frame: &[Vec<ContactBlob>],
    edges: &[MosaicEdge],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("contact-blob-stability.csv"))?;
    writer.write_record([
        "frame_a",
        "frame_b",
        "edge_accepted",
        "mask",
        "blob_a",
        "predicted_centroid_x_b",
        "predicted_centroid_y_b",
        "nearest_blob_b",
        "centroid_error_px",
        "anchor_a",
        "anchor_b",
        "anchor_error_px",
        "relative_vector_error_px",
        "relative_orientation_error_deg",
        "area_ratio",
        "anchor_relative_score",
        "support_score",
        "stable",
    ])?;
    for edge in edges.iter().filter(|edge| edge.inliers > 0) {
        let first_blobs = &blobs_by_frame[edge.a];
        let second_blobs = &blobs_by_frame[edge.b];
        let matches = contact_blob_matches(first_blobs, second_blobs, edge.transform_ab);
        for matched in matches {
            let first = &first_blobs[matched.first];
            let second = &second_blobs[matched.second];
            let (predicted_x, predicted_y) = edge
                .transform_ab
                .transform_point(first.centroid_x, first.centroid_y);
            writer.write_record([
                frame_name(edge.a),
                frame_name(edge.b),
                yes_no(edge.accepted).to_owned(),
                first.mask.name.to_owned(),
                first.blob_index.to_string(),
                format!("{predicted_x:.2}"),
                format!("{predicted_y:.2}"),
                second.blob_index.to_string(),
                format!("{:.2}", matched.centroid_error),
                first
                    .nearest_anchor
                    .as_ref()
                    .map_or_else(String::new, |anchor| {
                        format!("{}:{}:{}", anchor.source, anchor.kind, anchor.index)
                    }),
                second
                    .nearest_anchor
                    .as_ref()
                    .map_or_else(String::new, |anchor| {
                        format!("{}:{}:{}", anchor.source, anchor.kind, anchor.index)
                    }),
                matched
                    .anchor_error
                    .map_or_else(String::new, |value| format!("{value:.2}")),
                matched
                    .relative_vector_error
                    .map_or_else(String::new, |value| format!("{value:.2}")),
                matched
                    .orientation_error
                    .map_or_else(String::new, |value| format!("{:.2}", value.to_degrees())),
                format!("{:.3}", matched.area_ratio),
                format!("{:.4}", contact_blob_anchor_relative_score(&matched)),
                format!("{:.4}", matched.score),
                yes_no(contact_blob_match_is_stable(&matched)).to_owned(),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn contact_blobs_for_frame(frame_index: usize, frame: &FrameInput) -> Vec<ContactBlob> {
    let mut sorted = frame.raw.pixels().to_vec();
    sorted.sort_unstable();
    CONTACT_MASKS
        .into_iter()
        .flat_map(|mask| contact_blobs_for_mask(frame_index, frame, mask, &sorted))
        .collect()
}

fn contact_blobs_for_mask(
    frame_index: usize,
    frame: &FrameInput,
    mask: ContactMaskSpec,
    sorted: &[u8],
) -> Vec<ContactBlob> {
    let threshold = percentile_nearest_rank(sorted, mask.threshold_percentile());
    let width = frame.raw.width();
    let height = frame.raw.height();
    let selected = frame
        .raw
        .pixels()
        .iter()
        .map(|value| mask.selects(*value, threshold))
        .collect::<Vec<_>>();
    let mut visited = vec![false; selected.len()];
    let mut components = Vec::new();
    for index in 0..selected.len() {
        if visited[index] || !selected[index] {
            continue;
        }
        let component = flood_component(index, width, height, &selected, &mut visited);
        if component.len() < CONTACT_BLOB_MIN_AREA {
            continue;
        }
        components.push(component);
    }
    components.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| left.first().cmp(&right.first()))
    });
    components
        .iter()
        .take(CONTACT_BLOB_MAX_PER_MASK)
        .enumerate()
        .map(|(blob_index, component)| {
            describe_component(frame_index, frame, mask, blob_index, component)
        })
        .collect()
}

fn describe_component(
    frame_index: usize,
    frame: &FrameInput,
    mask: ContactMaskSpec,
    blob_index: usize,
    component: &[usize],
) -> ContactBlob {
    let width = frame.raw.width();
    let area = component.len();
    let (sum_x, sum_y) = component.iter().fold((0.0, 0.0), |(sum_x, sum_y), index| {
        (
            sum_x + (index % width) as f64,
            sum_y + (index / width) as f64,
        )
    });
    let centroid_x = sum_x / area as f64;
    let centroid_y = sum_y / area as f64;
    let nearest_anchor = nearest_topology_anchor(frame, centroid_x, centroid_y);
    let (anchor_dx, anchor_dy, anchor_distance, anchor_bearing) =
        nearest_anchor
            .as_ref()
            .map_or((0.0, 0.0, 0.0, 0.0), |anchor| {
                let dx = centroid_x - anchor.x;
                let dy = centroid_y - anchor.y;
                (dx, dy, dx.hypot(dy), dy.atan2(dx))
            });
    ContactBlob {
        frame_index,
        mask,
        blob_index,
        area,
        centroid_x,
        centroid_y,
        nearest_anchor,
        anchor_dx,
        anchor_dy,
        anchor_distance,
        anchor_bearing,
    }
}

fn flood_component(
    start: usize,
    width: usize,
    height: usize,
    selected: &[bool],
    visited: &mut [bool],
) -> Vec<usize> {
    let mut queue = VecDeque::from([start]);
    visited[start] = true;
    let mut component = Vec::new();
    while let Some(index) = queue.pop_front() {
        component.push(index);
        let x = index % width;
        let y = index / width;
        for dy in -1_isize..=1 {
            for dx in -1_isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                    continue;
                }
                let neighbor = ny as usize * width + nx as usize;
                if !visited[neighbor] && selected[neighbor] {
                    visited[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    component
}

fn nearest_topology_anchor(frame: &FrameInput, x: f64, y: f64) -> Option<ContactTopologyAnchor> {
    contact_topology_anchors(frame)
        .into_iter()
        .map(|mut anchor| {
            anchor.distance = (anchor.x - x).hypot(anchor.y - y);
            anchor.direction = (anchor.y - y).atan2(anchor.x - x);
            anchor
        })
        .min_by(|first, second| first.distance.total_cmp(&second.distance))
}

fn contact_topology_anchors(frame: &FrameInput) -> Vec<ContactTopologyAnchor> {
    let mut anchors = Vec::new();
    for (index, event) in frame.topology.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "hard",
            topology_kind_name(event.kind),
            event.x,
            event.y,
        ));
    }
    for (index, event) in frame.ridgemap_topology.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "ridgemap",
            topology_kind_name(event.kind),
            event.x,
            event.y,
        ));
    }
    for (index, event) in frame.topology_junction_candidates.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "junction_candidate",
            topology_kind_name(event.kind),
            event.x,
            event.y,
        ));
    }
    for (index, event) in frame.topology_trace_junction_candidates.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "trace_junction_candidate",
            topology_kind_name(event.kind),
            event.x,
            event.y,
        ));
    }
    for (index, endpoint) in frame.topology_endpoints.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "endpoint",
            endpoint_class_name(endpoint.class),
            endpoint.x,
            endpoint.y,
        ));
    }
    for (index, endpoint) in frame.ridgemap_endpoints.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "ridgemap_endpoint",
            endpoint_class_name(endpoint.class),
            endpoint.x,
            endpoint.y,
        ));
    }
    for (index, event) in frame.topology_soft.iter().enumerate() {
        anchors.push(contact_anchor(
            index,
            "soft",
            soft_topology_kind_name(event.kind),
            event.x,
            event.y,
        ));
    }
    anchors
}

fn contact_anchor(
    index: usize,
    source: &'static str,
    kind: &'static str,
    x: f64,
    y: f64,
) -> ContactTopologyAnchor {
    ContactTopologyAnchor {
        index,
        source,
        kind,
        x,
        y,
        distance: 0.0,
        direction: 0.0,
    }
}

fn contact_blob_matches(
    first_blobs: &[ContactBlob],
    second_blobs: &[ContactBlob],
    transform: SimilarityTransform,
) -> Vec<ContactBlobMatch> {
    let mut candidates = Vec::new();
    for (first_index, first) in first_blobs.iter().enumerate() {
        let (predicted_x, predicted_y) =
            transform.transform_point(first.centroid_x, first.centroid_y);
        for (second_index, second) in second_blobs.iter().enumerate() {
            if first.mask != second.mask {
                continue;
            }
            let centroid_error =
                (predicted_x - second.centroid_x).hypot(predicted_y - second.centroid_y);
            let (anchor_error, relative_vector_error, orientation_error) =
                contact_blob_anchor_relative_errors(first, second, transform);
            let area_ratio =
                first.area.min(second.area) as f64 / first.area.max(second.area) as f64;
            let score = contact_blob_match_score(
                centroid_error,
                anchor_error,
                relative_vector_error,
                orientation_error,
                area_ratio,
            );
            candidates.push(ContactBlobMatch {
                first: first_index,
                second: second_index,
                centroid_error,
                anchor_error,
                relative_vector_error,
                orientation_error,
                area_ratio,
                score,
            });
        }
    }
    candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut used_first = vec![false; first_blobs.len()];
    let mut used_second = vec![false; second_blobs.len()];
    let mut matches = Vec::new();
    for candidate in candidates {
        if !contact_blob_match_is_stable(&candidate)
            || used_first[candidate.first]
            || used_second[candidate.second]
        {
            continue;
        }
        used_first[candidate.first] = true;
        used_second[candidate.second] = true;
        matches.push(candidate);
    }
    matches
}

fn contact_blob_match_is_stable(candidate: &ContactBlobMatch) -> bool {
    candidate.centroid_error <= CONTACT_BLOB_STABLE_MAX_CENTROID_ERROR
        || contact_blob_anchor_relative_score(candidate) >= 0.60
}

fn contact_blob_match_score(
    centroid_error: f64,
    anchor_error: Option<f64>,
    relative_vector_error: Option<f64>,
    orientation_error: Option<f64>,
    area_ratio: f64,
) -> f64 {
    let centroid_score =
        (1.0 - centroid_error / CONTACT_BLOB_STABLE_MAX_CENTROID_ERROR).clamp(0.0, 1.0);
    let anchor_score = contact_blob_anchor_score(
        anchor_error,
        relative_vector_error,
        orientation_error,
        area_ratio,
    );
    centroid_score + CONTACT_BLOB_ANCHOR_SUPPORT_WEIGHT * anchor_score
}

fn contact_blob_anchor_relative_score(candidate: &ContactBlobMatch) -> f64 {
    contact_blob_anchor_score(
        candidate.anchor_error,
        candidate.relative_vector_error,
        candidate.orientation_error,
        candidate.area_ratio,
    )
}

fn contact_blob_anchor_score(
    anchor_error: Option<f64>,
    relative_vector_error: Option<f64>,
    orientation_error: Option<f64>,
    area_ratio: f64,
) -> f64 {
    let (Some(anchor_error), Some(relative_error), Some(orientation_error)) =
        (anchor_error, relative_vector_error, orientation_error)
    else {
        return 0.0;
    };
    let anchor_score = (1.0 - anchor_error / CONTACT_BLOB_STABLE_MAX_ANCHOR_ERROR).clamp(0.0, 1.0);
    let relative_score =
        (1.0 - relative_error / CONTACT_BLOB_STABLE_MAX_RELATIVE_ERROR).clamp(0.0, 1.0);
    let orientation_score =
        (1.0 - orientation_error / CONTACT_BLOB_STABLE_MAX_ORIENTATION_ERROR).clamp(0.0, 1.0);
    anchor_score * relative_score * orientation_score * area_ratio.clamp(0.0, 1.0)
}

fn contact_blob_anchor_relative_errors(
    first: &ContactBlob,
    second: &ContactBlob,
    transform: SimilarityTransform,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let (Some(first_anchor), Some(second_anchor)) = (
        first.nearest_anchor.as_ref(),
        second.nearest_anchor.as_ref(),
    ) else {
        return (None, None, None);
    };
    if !contact_topology_anchor_compatible(first_anchor, second_anchor) {
        return (None, None, None);
    }
    let (predicted_anchor_x, predicted_anchor_y) =
        transform.transform_point(first_anchor.x, first_anchor.y);
    let anchor_error =
        (predicted_anchor_x - second_anchor.x).hypot(predicted_anchor_y - second_anchor.y);
    let cos = transform.angle.cos();
    let sin = transform.angle.sin();
    let predicted_relative_x = first.anchor_dx * cos - first.anchor_dy * sin;
    let predicted_relative_y = first.anchor_dx * sin + first.anchor_dy * cos;
    let relative_error =
        (predicted_relative_x - second.anchor_dx).hypot(predicted_relative_y - second.anchor_dy);
    let orientation_error = axial_angle_delta(
        second.anchor_bearing,
        first.anchor_bearing + transform.angle,
    );
    (
        Some(anchor_error),
        Some(relative_error),
        Some(orientation_error),
    )
}

fn contact_topology_anchor_compatible(
    first: &ContactTopologyAnchor,
    second: &ContactTopologyAnchor,
) -> bool {
    first.kind == second.kind
        && matches!(
            (first.source, second.source),
            ("ridgemap", "ridgemap")
                | ("ridgemap_endpoint", "ridgemap_endpoint")
                | ("hard", "hard")
                | ("endpoint", "endpoint")
                | ("soft", "soft")
                | ("junction_candidate", "junction_candidate")
                | ("trace_junction_candidate", "trace_junction_candidate")
        )
}

fn summarize_contact_blob_matches(matches: &[ContactBlobMatch]) -> ContactBlobSupportSummary {
    ContactBlobSupportSummary {
        matches: matches.len(),
        weighted_support: matches.iter().map(|matched| matched.score).sum(),
        mean_centroid_error: mean(matches.iter().map(|matched| matched.centroid_error)),
        mean_anchor_error: mean(matches.iter().filter_map(|matched| matched.anchor_error)),
        mean_relative_error: mean(
            matches
                .iter()
                .filter_map(|matched| matched.relative_vector_error),
        ),
        mean_orientation_error_degrees: mean(
            matches
                .iter()
                .filter_map(|matched| matched.orientation_error)
                .map(f64::to_degrees),
        ),
        mean_area_ratio: mean(matches.iter().map(|matched| matched.area_ratio)),
    }
}

fn percentile_nearest_rank(sorted: &[u8], percentile: f64) -> u8 {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0;
    let mut count = 0;
    for value in values {
        total += value;
        count += 1;
    }
    if count == 0 {
        f64::NAN
    } else {
        total / count as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_contact_percentiles_are_complementary_thresholds() {
        let pixels = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        assert_eq!(
            percentile_nearest_rank(
                &pixels,
                ContactMaskSpec::new("test", ContactMaskKind::Peak, 0.90).threshold_percentile()
            ),
            90
        );
        assert_eq!(
            percentile_nearest_rank(
                &pixels,
                ContactMaskSpec::new("test", ContactMaskKind::Low, 0.90).threshold_percentile()
            ),
            10
        );
    }
}
