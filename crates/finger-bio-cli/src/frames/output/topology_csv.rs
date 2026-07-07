use super::*;

pub(in crate::frames) fn write_frame_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-events.csv"))?;
    writer.write_record([
        "frame",
        "event_index",
        "kind",
        "x",
        "y",
        "other_x",
        "other_y",
        "confidence",
        "boundary_distance",
        "directions_deg",
        "gap_length",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            writer.write_record([
                frame_name(frame_index),
                event_index.to_string(),
                topology_kind_name(event.kind).to_owned(),
                format!("{:.1}", event.x),
                format!("{:.1}", event.y),
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                format!("{:.3}", event.confidence),
                format!("{:.2}", event.boundary_distance),
                directions,
                event
                    .gap_length
                    .map_or_else(String::new, |value| format!("{value:.2}")),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_endpoint_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-endpoints.csv"))?;
    writer.write_record([
        "frame",
        "endpoint_index",
        "class",
        "x",
        "y",
        "outward_direction_deg",
        "confidence",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (endpoint_index, endpoint) in frame.topology_endpoints.iter().enumerate() {
            writer.write_record([
                frame_name(frame_index),
                endpoint_index.to_string(),
                endpoint_class_name(endpoint.class).to_owned(),
                format!("{:.1}", endpoint.x),
                format!("{:.1}", endpoint.y),
                format!("{:.1}", endpoint.outward_direction.to_degrees()),
                format!("{:.3}", endpoint.confidence),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_soft_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-soft.csv"))?;
    writer.write_record([
        "frame",
        "event_index",
        "kind",
        "x",
        "y",
        "other_x",
        "other_y",
        "confidence",
        "directions_deg",
        "length",
        "uncertainty_fraction",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology_soft.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            writer.write_record([
                frame_name(frame_index),
                event_index.to_string(),
                soft_topology_kind_name(event.kind).to_owned(),
                format!("{:.1}", event.x),
                format!("{:.1}", event.y),
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                format!("{:.3}", event.confidence),
                directions,
                format!("{:.2}", event.length),
                format!("{:.3}", event.uncertainty_fraction),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn endpoint_class_name(class: RidgeEndpointClass) -> &'static str {
    match class {
        RidgeEndpointClass::Ordinary => "ordinary",
        RidgeEndpointClass::BorderTruncated => "border_truncated",
        RidgeEndpointClass::UncertaintyTruncated => "uncertainty_truncated",
    }
}

pub(in crate::frames) fn soft_topology_kind_name(kind: SoftTopologyKind) -> &'static str {
    match kind {
        SoftTopologyKind::Continuation => "continuation",
        SoftTopologyKind::Junction => "junction",
        SoftTopologyKind::BranchAnomaly => "branch_anomaly",
    }
}

pub(in crate::frames) fn write_frame_topology_junction_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-junctions.csv"))?;
    writer.write_record([
        "frame",
        "candidate_index",
        "kind",
        "x",
        "y",
        "confidence",
        "boundary_distance",
        "directions_deg",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_junction_candidates.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            writer.write_record([
                frame_name(frame_index),
                candidate_index.to_string(),
                topology_kind_name(event.kind).to_owned(),
                format!("{:.1}", event.x),
                format!("{:.1}", event.y),
                format!("{:.3}", event.confidence),
                format!("{:.2}", event.boundary_distance),
                directions,
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_rejection_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-rejections.csv"))?;
    writer.write_record([
        "frame",
        "rejection_index",
        "reason",
        "seed_x",
        "seed_y",
        "anchor_x",
        "anchor_y",
        "confidence",
        "foreground_confidence",
        "boundary_distance",
        "raw_branch_count",
        "sustained_branch_count",
        "raw_branch_lengths",
        "raw_branch_directions_deg",
        "sustained_branch_lengths",
        "sustained_branch_directions_deg",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (rejection_index, rejection) in frame.topology_junction_rejections.iter().enumerate() {
            writer.write_record([
                frame_name(frame_index),
                rejection_index.to_string(),
                topology_junction_rejection_reason_name(rejection.reason).to_owned(),
                format!("{:.1}", rejection.seed_x),
                format!("{:.1}", rejection.seed_y),
                format!("{:.1}", rejection.x),
                format!("{:.1}", rejection.y),
                format!("{:.3}", rejection.confidence),
                format!("{:.3}", rejection.foreground_confidence),
                format!("{:.2}", rejection.boundary_distance),
                rejection.raw_branch_count.to_string(),
                rejection.sustained_branch_count.to_string(),
                format_float_list(&rejection.raw_branch_lengths),
                format_angle_list(&rejection.raw_branch_directions),
                format_float_list(&rejection.sustained_branch_lengths),
                format_angle_list(&rejection.sustained_branch_directions),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_trace_junction_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("topology-trace-junctions.csv"))?;
    writer.write_record([
        "frame",
        "candidate_index",
        "kind",
        "x",
        "y",
        "confidence",
        "boundary_distance",
        "directions_deg",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_trace_junction_candidates.iter().enumerate()
        {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            writer.write_record([
                frame_name(frame_index),
                candidate_index.to_string(),
                topology_kind_name(event.kind).to_owned(),
                format!("{:.1}", event.x),
                format!("{:.1}", event.y),
                format!("{:.3}", event.confidence),
                format!("{:.2}", event.boundary_distance),
                directions,
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_ridge_course_vectors_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridge-course-vectors.csv"))?;
    writer.write_record([
        "frame",
        "course_id",
        "sample_id",
        "x",
        "y",
        "angle_deg",
        "coherence",
        "arc_length",
        "s_norm",
        "course_length",
        "curvature_deg_per_px",
        "pixel_count",
        "start_degree",
        "end_degree",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for sample in ridge_course_vectors(frame) {
            writer.write_record([
                frame_name(frame_index),
                sample.course_id.to_string(),
                sample.sample_id.to_string(),
                format!("{:.2}", sample.x),
                format!("{:.2}", sample.y),
                format!("{:.2}", sample.angle.to_degrees()),
                format!("{:.3}", sample.coherence),
                format!("{:.2}", sample.arc_length),
                format!("{:.3}", sample.normalized_arc_length),
                format!("{:.2}", sample.course_length),
                format!("{:.3}", sample.curvature.to_degrees()),
                sample.pixel_count.to_string(),
                sample.start_degree.to_string(),
                sample.end_degree.to_string(),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_anchor_descriptor_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let descriptors = frame_topology_anchor_descriptors(frames);
    let mut writer = csv::Writer::from_path(output_dir.join("topology-anchor-descriptors.csv"))?;
    writer.write_record([
        "frame",
        "anchor_index",
        "kind",
        "x",
        "y",
        "reference_direction_deg",
        "confidence",
        "branch_directions_deg",
        "valid_cells",
        "mean_coherence",
        "cells_dx",
        "cells_dy",
        "cells_relative_orientation_deg",
        "cells_coherence",
        "cells_valid",
    ])?;
    for descriptor in &descriptors {
        let valid_cells = descriptor.cells.iter().filter(|cell| cell.valid).count();
        let mean_coherence = descriptor
            .cells
            .iter()
            .filter(|cell| cell.valid)
            .map(|cell| cell.coherence)
            .sum::<f64>()
            / valid_cells.max(1) as f64;
        writer.write_record([
            frame_name(descriptor.frame),
            descriptor.anchor_index.to_string(),
            topology_anchor_kind_name(descriptor.kind).to_owned(),
            format!("{:.1}", descriptor.x),
            format!("{:.1}", descriptor.y),
            format!("{:.1}", descriptor.reference_direction.to_degrees()),
            format!("{:.3}", descriptor.confidence),
            format_angle_list(&descriptor.branch_directions),
            valid_cells.to_string(),
            format!("{:.3}", mean_coherence),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dx)
                    .collect::<Vec<_>>(),
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dy)
                    .collect::<Vec<_>>(),
            ),
            format_angle_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.relative_orientation)
                    .collect::<Vec<_>>(),
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.coherence)
                    .collect::<Vec<_>>(),
            ),
            descriptor
                .cells
                .iter()
                .map(|cell| if cell.valid { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(";"),
        ])?;
    }
    writer.flush()?;
    Ok(())
}
