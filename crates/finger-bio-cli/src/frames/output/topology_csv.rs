use super::*;

pub(in crate::frames) fn write_frame_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,event_index,kind,x,y,other_x,other_y,confidence,boundary_distance,directions_deg,gap_length\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{},{},{:.3},{:.2},{},{}\n",
                frame_name(frame_index),
                event_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event.confidence,
                event.boundary_distance,
                directions,
                event
                    .gap_length
                    .map_or_else(String::new, |value| format!("{value:.2}")),
            ));
        }
    }
    fs::write(output_dir.join("topology-events.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_endpoint_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from("frame,endpoint_index,class,x,y,outward_direction_deg,confidence\n");
    for (frame_index, frame) in frames.iter().enumerate() {
        for (endpoint_index, endpoint) in frame.topology_endpoints.iter().enumerate() {
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.1},{:.3}\n",
                frame_name(frame_index),
                endpoint_index,
                endpoint_class_name(endpoint.class),
                endpoint.x,
                endpoint.y,
                endpoint.outward_direction.to_degrees(),
                endpoint.confidence,
            ));
        }
    }
    fs::write(output_dir.join("topology-endpoints.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_soft_topology_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,event_index,kind,x,y,other_x,other_y,confidence,directions_deg,length,uncertainty_fraction\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (event_index, event) in frame.topology_soft.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{},{},{:.3},{},{:.2},{:.3}\n",
                frame_name(frame_index),
                event_index,
                soft_topology_kind_name(event.kind),
                event.x,
                event.y,
                event
                    .other_x
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event
                    .other_y
                    .map_or_else(String::new, |value| format!("{value:.1}")),
                event.confidence,
                directions,
                event.length,
                event.uncertainty_fraction,
            ));
        }
    }
    fs::write(output_dir.join("topology-soft.csv"), csv)?;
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
    let mut csv = String::from(
        "frame,candidate_index,kind,x,y,confidence,boundary_distance,directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_junction_candidates.iter().enumerate() {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.3},{:.2},{}\n",
                frame_name(frame_index),
                candidate_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event.confidence,
                event.boundary_distance,
                directions,
            ));
        }
    }
    fs::write(output_dir.join("topology-junctions.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_rejection_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,rejection_index,reason,seed_x,seed_y,anchor_x,anchor_y,confidence,foreground_confidence,boundary_distance,raw_branch_count,sustained_branch_count,raw_branch_lengths,raw_branch_directions_deg,sustained_branch_lengths,sustained_branch_directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (rejection_index, rejection) in frame.topology_junction_rejections.iter().enumerate() {
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.1},{:.1},{:.3},{:.3},{:.2},{},{},{},{},{},{}\n",
                frame_name(frame_index),
                rejection_index,
                topology_junction_rejection_reason_name(rejection.reason),
                rejection.seed_x,
                rejection.seed_y,
                rejection.x,
                rejection.y,
                rejection.confidence,
                rejection.foreground_confidence,
                rejection.boundary_distance,
                rejection.raw_branch_count,
                rejection.sustained_branch_count,
                format_float_list(&rejection.raw_branch_lengths),
                format_angle_list(&rejection.raw_branch_directions),
                format_float_list(&rejection.sustained_branch_lengths),
                format_angle_list(&rejection.sustained_branch_directions),
            ));
        }
    }
    fs::write(output_dir.join("topology-rejections.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_trace_junction_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let mut csv = String::from(
        "frame,candidate_index,kind,x,y,confidence,boundary_distance,directions_deg\n",
    );
    for (frame_index, frame) in frames.iter().enumerate() {
        for (candidate_index, event) in frame.topology_trace_junction_candidates.iter().enumerate()
        {
            let directions = event
                .directions
                .iter()
                .map(|angle| format!("{:.1}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";");
            csv.push_str(&format!(
                "{},{},{},{:.1},{:.1},{:.3},{:.2},{}\n",
                frame_name(frame_index),
                candidate_index,
                topology_kind_name(event.kind),
                event.x,
                event.y,
                event.confidence,
                event.boundary_distance,
                directions,
            ));
        }
    }
    fs::write(output_dir.join("topology-trace-junctions.csv"), csv)?;
    Ok(())
}

pub(in crate::frames) fn write_frame_topology_anchor_descriptor_csv(
    output_dir: &Path,
    frames: &[FrameInput],
) -> AppResult<()> {
    let descriptors = frame_topology_anchor_descriptors(frames);
    let mut csv = String::from(
        "frame,anchor_index,kind,x,y,reference_direction_deg,confidence,branch_directions_deg,valid_cells,mean_coherence,cells_dx,cells_dy,cells_relative_orientation_deg,cells_coherence,cells_valid\n",
    );
    for descriptor in &descriptors {
        let valid_cells = descriptor.cells.iter().filter(|cell| cell.valid).count();
        let mean_coherence = descriptor
            .cells
            .iter()
            .filter(|cell| cell.valid)
            .map(|cell| cell.coherence)
            .sum::<f64>()
            / valid_cells.max(1) as f64;
        csv.push_str(&format!(
            "{},{},{},{:.1},{:.1},{:.1},{:.3},{},{},{:.3},{},{},{},{},{}\n",
            frame_name(descriptor.frame),
            descriptor.anchor_index,
            topology_anchor_kind_name(descriptor.kind),
            descriptor.x,
            descriptor.y,
            descriptor.reference_direction.to_degrees(),
            descriptor.confidence,
            format_angle_list(&descriptor.branch_directions),
            valid_cells,
            mean_coherence,
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dx)
                    .collect::<Vec<_>>()
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.dy)
                    .collect::<Vec<_>>()
            ),
            format_angle_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.relative_orientation)
                    .collect::<Vec<_>>()
            ),
            format_float_list(
                &descriptor
                    .cells
                    .iter()
                    .map(|cell| cell.coherence)
                    .collect::<Vec<_>>()
            ),
            descriptor
                .cells
                .iter()
                .map(|cell| if cell.valid { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(";"),
        ));
    }
    fs::write(output_dir.join("topology-anchor-descriptors.csv"), csv)?;
    Ok(())
}
