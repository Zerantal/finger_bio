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

pub(in crate::frames) fn write_frame_ridgemap_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridgemap-topology-events.csv"))?;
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
        for (event_index, event) in frame.ridgemap_topology.iter().enumerate() {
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

pub(in crate::frames) fn write_frame_ridgemap_topology_endpoint_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridgemap-topology-endpoints.csv"))?;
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
        for (endpoint_index, endpoint) in frame.ridgemap_endpoints.iter().enumerate() {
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

pub(in crate::frames) fn write_frame_ridgemap_topology_diagnostics_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridgemap-topology-diagnostics.csv"))?;
    writer.write_record([
        "frame",
        "diagnostic_index",
        "node_id",
        "status",
        "reason",
        "x",
        "y",
        "confidence",
        "boundary_distance",
        "incident_courses",
        "arm_count",
        "min_sustained_arm_length",
        "directions_deg",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for (diagnostic_index, diagnostic) in frame.ridgemap_topology_diagnostics.iter().enumerate()
        {
            let directions = diagnostic
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            writer.write_record([
                frame_name(frame_index),
                diagnostic_index.to_string(),
                diagnostic.node_id.0.to_string(),
                ridgemap_diagnostic_status_name(diagnostic.status).to_owned(),
                ridgemap_diagnostic_reason_name(diagnostic.reason).to_owned(),
                format!("{:.1}", diagnostic.x),
                format!("{:.1}", diagnostic.y),
                format!("{:.3}", diagnostic.confidence),
                format!("{:.2}", diagnostic.boundary_distance),
                diagnostic.incident_courses.to_string(),
                diagnostic.arm_count.to_string(),
                format!("{:.2}", diagnostic.min_sustained_arm_length),
                directions,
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

pub(in crate::frames) fn write_frame_ridgemap_soft_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridgemap-topology-soft.csv"))?;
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
        for (event_index, event) in frame.ridgemap_soft_topology.iter().enumerate() {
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

fn ridgemap_diagnostic_status_name(status: RidgeMapTopologyDiagnosticStatus) -> &'static str {
    match status {
        RidgeMapTopologyDiagnosticStatus::Accepted => "accepted",
        RidgeMapTopologyDiagnosticStatus::Candidate => "candidate",
        RidgeMapTopologyDiagnosticStatus::Rejected => "rejected",
    }
}

fn ridgemap_diagnostic_reason_name(reason: RidgeMapTopologyDiagnosticReason) -> &'static str {
    match reason {
        RidgeMapTopologyDiagnosticReason::AcceptedBifurcation => "accepted_bifurcation",
        RidgeMapTopologyDiagnosticReason::CandidateSpur => "candidate_spur",
        RidgeMapTopologyDiagnosticReason::ShortArm => "short_arm",
        RidgeMapTopologyDiagnosticReason::NearBoundary => "near_boundary",
        RidgeMapTopologyDiagnosticReason::InvalidGeometry => "invalid_geometry",
        RidgeMapTopologyDiagnosticReason::LowConfidence => "low_confidence",
        RidgeMapTopologyDiagnosticReason::InsufficientSustainedBranches => {
            "insufficient_sustained_branches"
        }
    }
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

pub(in crate::frames) fn write_frame_ridge_map_csvs(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    write_frame_ridge_map_nodes_csv(output_dir, frames)?;
    write_frame_ridge_map_courses_csv(output_dir, frames)?;
    Ok(())
}

fn write_frame_ridge_map_nodes_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridge-map-nodes.csv"))?;
    writer.write_record([
        "frame",
        "node_id",
        "kind",
        "x",
        "y",
        "confidence",
        "boundary_side",
        "incident_courses",
        "hard_topology_degree",
        "graph_arm_directions_deg",
        "graph_arm_traced_lengths_px",
        "graph_arm_confidences",
        "graph_orientation_confidence",
        "junction_min_arm_length_px",
        "junction_confidence",
        "junction_angle_gaps_deg",
        "endpoint_course_direction_deg",
        "endpoint_outward_direction_deg",
        "endpoint_orientation_confidence",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for node in &frame.topology_ridge_map.nodes {
            if ridge_map_node_is_boundary_artifact(frame, node.id) {
                continue;
            }
            let arms = ridge_map_node_arm_tangents(frame, node.id);
            let arm_confidence = ridge_map_node_orientation_confidence(node.kind, &arms);
            let junction_min_arm_length = ridge_map_junction_min_arm_length(node.kind, &arms);
            let junction_confidence = ridge_map_junction_confidence(node.kind, &arms);
            let junction_angle_gaps = if arms.len() >= 3 {
                ridge_map_junction_angle_gaps(&arms)
            } else {
                Vec::new()
            };
            let endpoint_course_direction = (arms.len() == 1).then(|| arms[0].direction);
            let endpoint_outward_direction = endpoint_course_direction
                .map(|direction| wrap_degrees(direction.to_degrees() + 180.0));
            let endpoint_confidence = (arms.len() == 1).then(|| arms[0].confidence);
            writer.write_record([
                frame_name(frame_index),
                node.id.0.to_string(),
                ridge_node_kind_name(node.kind).to_owned(),
                format!("{:.2}", node.position.x),
                format!("{:.2}", node.position.y),
                format!("{:.3}", node.confidence),
                node.boundary_side.map_or_else(String::new, |side| {
                    ridge_boundary_side_name(side).to_owned()
                }),
                frame
                    .topology_ridge_map
                    .incident_courses(node.id)
                    .len()
                    .to_string(),
                frame
                    .topology_ridge_map
                    .hard_topology_degree(node.id)
                    .to_string(),
                format_angle_list(&arms.iter().map(|arm| arm.direction).collect::<Vec<_>>()),
                arms.iter()
                    .map(|arm| format!("{:.2}", arm.traced_length))
                    .collect::<Vec<_>>()
                    .join(";"),
                arms.iter()
                    .map(|arm| format!("{:.3}", arm.confidence))
                    .collect::<Vec<_>>()
                    .join(";"),
                arm_confidence.map_or_else(String::new, |value| format!("{value:.3}")),
                junction_min_arm_length.map_or_else(String::new, |value| format!("{value:.2}")),
                junction_confidence.map_or_else(String::new, |value| format!("{value:.3}")),
                junction_angle_gaps
                    .iter()
                    .map(|gap| format!("{gap:.1}"))
                    .collect::<Vec<_>>()
                    .join(";"),
                endpoint_course_direction
                    .map_or_else(String::new, |angle| format!("{:.1}", angle.to_degrees())),
                endpoint_outward_direction.map_or_else(String::new, |angle| format!("{angle:.1}")),
                endpoint_confidence.map_or_else(String::new, |value| format!("{value:.3}")),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn write_frame_ridge_map_courses_csv(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("ridge-map-courses.csv"))?;
    writer.write_record([
        "frame",
        "course_id",
        "from_node",
        "to_node",
        "from_kind",
        "to_kind",
        "kind",
        "topology_role",
        "confidence",
        "length",
        "chord_direction_deg",
        "start_tangent_deg",
        "end_tangent_deg",
        "mean_contact",
        "support_pixel_count",
        "inferred_sample_count",
        "inferred_fraction",
        "inferred_runs",
        "polyline_points",
    ])?;
    for (frame_index, frame) in frames.iter().enumerate() {
        for course in &frame.topology_ridge_map.courses {
            if ridge_map_course_is_boundary_artifact(frame, course) {
                continue;
            }
            let from_node = frame.topology_ridge_map.node(course.from);
            let to_node = frame.topology_ridge_map.node(course.to);
            writer.write_record([
                frame_name(frame_index),
                course.id.0.to_string(),
                course.from.0.to_string(),
                course.to.0.to_string(),
                from_node
                    .map_or("", |node| ridge_node_kind_name(node.kind))
                    .to_owned(),
                to_node
                    .map_or("", |node| ridge_node_kind_name(node.kind))
                    .to_owned(),
                ridge_course_kind_name(course.kind).to_owned(),
                ridge_topology_role_name(course.topology_role).to_owned(),
                format!("{:.3}", course.confidence),
                format!("{:.2}", course.length()),
                course
                    .chord_direction()
                    .map_or_else(String::new, |angle| format!("{:.2}", angle.to_degrees())),
                course
                    .tangent_from_start(true, 10.0)
                    .map_or_else(String::new, |angle| format!("{:.2}", angle.to_degrees())),
                course
                    .tangent_from_start(false, 10.0)
                    .map_or_else(String::new, |angle| format!("{:.2}", angle.to_degrees())),
                course
                    .evidence
                    .mean_contact
                    .map_or_else(String::new, |value| format!("{value:.3}")),
                course.evidence.support_pixel_count.to_string(),
                course
                    .evidence
                    .sample_inferred
                    .iter()
                    .filter(|value| **value)
                    .count()
                    .to_string(),
                format!("{:.3}", course.evidence.inferred_fraction),
                ridge_map_inferred_runs(course),
                course
                    .polyline
                    .iter()
                    .map(|point| format!("{:.1}:{:.1}", point.x, point.y))
                    .collect::<Vec<_>>()
                    .join(";"),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn ridge_map_node_is_boundary_artifact(frame: &FrameInput, node_id: RidgeNodeId) -> bool {
    let Some(node) = frame.topology_ridge_map.node(node_id) else {
        return false;
    };
    if node.kind != RidgeNodeKind::BoundaryExit {
        return false;
    }
    let incident = frame.topology_ridge_map.incident_courses(node_id);
    !incident.is_empty()
        && incident
            .iter()
            .all(|course| ridge_map_course_is_boundary_artifact(frame, course))
}

fn ridge_map_course_is_boundary_artifact(frame: &FrameInput, course: &RidgeCourse) -> bool {
    let from_boundary = frame
        .topology_ridge_map
        .node(course.from)
        .is_some_and(|node| node.kind == RidgeNodeKind::BoundaryExit);
    let to_boundary = frame
        .topology_ridge_map
        .node(course.to)
        .is_some_and(|node| node.kind == RidgeNodeKind::BoundaryExit);
    from_boundary
        && to_boundary
        && course.polyline.iter().all(|point| {
            point.x <= 0.0
                || point.y <= 0.0
                || point.x >= (frame.raw.width() - 1) as f64
                || point.y >= (frame.raw.height() - 1) as f64
        })
}

fn ridge_map_node_arm_tangents(
    frame: &FrameInput,
    node_id: RidgeNodeId,
) -> Vec<finger_bio_core::RidgeCourseTangent> {
    const GRAPH_ARM_TRACE_DISTANCE: f64 = 12.0;
    let mut arms = frame
        .topology_ridge_map
        .incident_courses(node_id)
        .into_iter()
        .filter(|course| !ridge_map_course_is_boundary_artifact(frame, course))
        .filter_map(|course| course.tangent_from_node(node_id, GRAPH_ARM_TRACE_DISTANCE))
        .collect::<Vec<_>>();
    arms.sort_by(|left, right| left.direction.total_cmp(&right.direction));
    arms
}

fn ridge_map_node_orientation_confidence(
    node_kind: RidgeNodeKind,
    arms: &[finger_bio_core::RidgeCourseTangent],
) -> Option<f64> {
    match node_kind {
        RidgeNodeKind::Junction => ridge_map_junction_confidence(node_kind, arms),
        _ if arms.is_empty() => None,
        _ => Some(arms.iter().map(|arm| arm.confidence).sum::<f64>() / arms.len() as f64),
    }
}

fn ridge_map_junction_min_arm_length(
    node_kind: RidgeNodeKind,
    arms: &[finger_bio_core::RidgeCourseTangent],
) -> Option<f64> {
    if node_kind != RidgeNodeKind::Junction || arms.len() < 3 {
        return None;
    }
    arms.iter()
        .map(|arm| arm.traced_length)
        .min_by(f64::total_cmp)
}

fn ridge_map_junction_confidence(
    node_kind: RidgeNodeKind,
    arms: &[finger_bio_core::RidgeCourseTangent],
) -> Option<f64> {
    if node_kind != RidgeNodeKind::Junction || arms.len() < 3 {
        return None;
    }
    arms.iter().map(|arm| arm.confidence).min_by(f64::total_cmp)
}

fn ridge_map_junction_angle_gaps(arms: &[finger_bio_core::RidgeCourseTangent]) -> Vec<f64> {
    if arms.len() < 2 {
        return Vec::new();
    }
    let mut angles = arms
        .iter()
        .map(|arm| arm.direction.to_degrees().rem_euclid(360.0))
        .collect::<Vec<_>>();
    angles.sort_by(f64::total_cmp);
    let mut gaps = Vec::with_capacity(angles.len());
    for index in 0..angles.len() {
        let next = angles[(index + 1) % angles.len()];
        let current = angles[index];
        gaps.push((next - current).rem_euclid(360.0));
    }
    gaps
}

fn wrap_degrees(degrees: f64) -> f64 {
    let wrapped = (degrees + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 { 180.0 } else { wrapped }
}

fn ridge_map_inferred_runs(course: &RidgeCourse) -> String {
    let mut runs = Vec::new();
    let mut start = None;
    for (index, inferred) in course.evidence.sample_inferred.iter().enumerate() {
        match (start, *inferred) {
            (None, true) => start = Some(index),
            (Some(run_start), false) => {
                runs.push(format!("{run_start}:{}", index - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(run_start) = start {
        runs.push(format!(
            "{}:{}",
            run_start,
            course.evidence.sample_inferred.len() - 1
        ));
    }
    runs.join(";")
}

pub(in crate::frames) fn ridge_node_kind_name(kind: RidgeNodeKind) -> &'static str {
    match kind {
        RidgeNodeKind::Endpoint => "endpoint",
        RidgeNodeKind::Junction => "junction",
        RidgeNodeKind::BoundaryExit => "boundary_exit",
        RidgeNodeKind::InterpolationAnchor => "interpolation_anchor",
        RidgeNodeKind::ProjectionAnchor => "projection_anchor",
    }
}

pub(in crate::frames) fn ridge_course_kind_name(kind: RidgeCourseKind) -> &'static str {
    match kind {
        RidgeCourseKind::ObservedSkeleton => "observed_skeleton",
        RidgeCourseKind::InterpolatedGap => "interpolated_gap",
    }
}

pub(in crate::frames) fn ridge_topology_role_name(role: RidgeTopologyRole) -> &'static str {
    match role {
        RidgeTopologyRole::Core => "core",
        RidgeTopologyRole::Candidate => "candidate",
        RidgeTopologyRole::Excluded => "excluded",
    }
}

pub(in crate::frames) fn ridge_boundary_side_name(side: RidgeBoundarySide) -> &'static str {
    match side {
        RidgeBoundarySide::Top => "top",
        RidgeBoundarySide::Right => "right",
        RidgeBoundarySide::Bottom => "bottom",
        RidgeBoundarySide::Left => "left",
    }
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
    source: TopologyFeatureSource,
) -> AppResult<()> {
    let descriptors = frame_topology_anchor_descriptors(frames, source);
    let mut writer = csv::Writer::from_path(output_dir.join("topology-anchor-descriptors.csv"))?;
    writer.write_record([
        "topology_source",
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
            topology_feature_source_name(source).to_owned(),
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
