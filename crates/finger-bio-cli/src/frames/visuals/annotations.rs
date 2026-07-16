use super::*;

const ANNOTATION_LINE_WIDTH: usize = 2;
const ANNOTATION_ARROW_WIDTH: usize = ANNOTATION_LINE_WIDTH;
const ANNOTATION_CIRCLE_WIDTH: usize = ANNOTATION_LINE_WIDTH;
const ANNOTATION_CROSS_WIDTH: usize = ANNOTATION_LINE_WIDTH;
const ANNOTATION_CIRCLE_RADIUS: f64 = 2.0;
const ANNOTATION_CROSS_RADIUS: f64 = 2.0;

pub(super) fn feature_annotations(features: &[Feature]) -> Vec<GalleryAnnotation> {
    features
        .iter()
        .map(|feature| GalleryAnnotation::Cross {
            x: feature.x as f64,
            y: feature.y as f64,
            color: KEYPOINT,
            radius: ANNOTATION_CROSS_RADIUS,
            width: ANNOTATION_CROSS_WIDTH,
        })
        .collect()
}

pub(crate) fn endpoint_annotations(endpoints: &[RidgeTopologyEndpoint]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for endpoint in endpoints {
        let color = match endpoint.class {
            RidgeEndpointClass::Ordinary => ENDPOINT_ORDINARY,
            RidgeEndpointClass::BorderTruncated => ENDPOINT_BORDER,
            RidgeEndpointClass::UncertaintyTruncated => ENDPOINT_UNCERTAIN,
        };
        match endpoint.class {
            RidgeEndpointClass::BorderTruncated => {
                annotations.push(GalleryAnnotation::Circle {
                    x: endpoint.x,
                    y: endpoint.y,
                    radius: ANNOTATION_CIRCLE_RADIUS,
                    color,
                    width: ANNOTATION_CIRCLE_WIDTH,
                });
            }
            RidgeEndpointClass::Ordinary | RidgeEndpointClass::UncertaintyTruncated => {
                annotations.push(GalleryAnnotation::Cross {
                    x: endpoint.x,
                    y: endpoint.y,
                    color,
                    radius: ANNOTATION_CROSS_RADIUS,
                    width: ANNOTATION_CROSS_WIDTH,
                });
            }
        }
        annotations.push(GalleryAnnotation::Arrow {
            x0: endpoint.x,
            y0: endpoint.y,
            x1: endpoint.x + endpoint.outward_direction.cos() * 10.0,
            y1: endpoint.y + endpoint.outward_direction.sin() * 10.0,
            color,
            width: ANNOTATION_ARROW_WIDTH,
        });
    }
    annotations
}

pub(crate) fn topology_annotations(events: &[RidgeTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            RidgeTopologyKind::Ending => ENDING,
            RidgeTopologyKind::Bifurcation => BIFURCATION,
            RidgeTopologyKind::Spur => SPUR,
            RidgeTopologyKind::Gap => GAP,
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: ANNOTATION_LINE_WIDTH,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: ANNOTATION_ARROW_WIDTH,
            });
        }
        annotations.push(topology_event_center_annotation(
            event.kind, event.x, event.y, color,
        ));
    }
    annotations
}

pub(super) fn soft_topology_annotations(events: &[SoftTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            SoftTopologyKind::Continuation => SOFT_CONTINUATION,
            SoftTopologyKind::Junction => SOFT_JUNCTION,
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: ANNOTATION_LINE_WIDTH,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * soft_topology_direction_length(event.kind),
                y1: event.y + direction.sin() * soft_topology_direction_length(event.kind),
                color,
                width: ANNOTATION_ARROW_WIDTH,
            });
        }
        annotations.push(soft_topology_event_center_annotation(
            event.kind, event.x, event.y, color,
        ));
    }
    annotations
}

pub(super) fn topology_candidate_annotations(
    candidates: &[RidgeTopologyEvent],
    rejections: &[TopologyJunctionRejection],
    accepted: &[RidgeTopologyEvent],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in candidates {
        annotations.push(GalleryAnnotation::FilledCircle {
            x: event.x,
            y: event.y,
            radius: ANNOTATION_CIRCLE_RADIUS,
            color: CANDIDATE,
        });
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * 10.0,
                y1: event.y + direction.sin() * 10.0,
                color: CANDIDATE,
                width: ANNOTATION_ARROW_WIDTH,
            });
        }
    }
    for rejection in rejections {
        annotations.push(GalleryAnnotation::FilledCircle {
            x: rejection.x,
            y: rejection.y,
            radius: ANNOTATION_CIRCLE_RADIUS,
            color: REJECTED,
        });
        for direction in &rejection.sustained_branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: rejection.x,
                y0: rejection.y,
                x1: rejection.x + direction.cos() * 10.0,
                y1: rejection.y + direction.sin() * 10.0,
                color: REJECTED,
                width: ANNOTATION_ARROW_WIDTH,
            });
        }
    }
    for event in accepted {
        let color = match event.kind {
            RidgeTopologyKind::Ending => ENDING,
            RidgeTopologyKind::Bifurcation => BIFURCATION,
            RidgeTopologyKind::Spur => SPUR,
            RidgeTopologyKind::Gap => GAP,
        };
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: ANNOTATION_ARROW_WIDTH,
            });
        }
        annotations.push(topology_event_center_annotation(
            event.kind, event.x, event.y, color,
        ));
    }
    annotations
}

fn topology_event_center_annotation(
    kind: RidgeTopologyKind,
    x: f64,
    y: f64,
    color: [u8; 3],
) -> GalleryAnnotation {
    match kind {
        RidgeTopologyKind::Bifurcation | RidgeTopologyKind::Spur => {
            GalleryAnnotation::FilledCircle {
                x,
                y,
                radius: ANNOTATION_CIRCLE_RADIUS,
                color,
            }
        }
        RidgeTopologyKind::Ending | RidgeTopologyKind::Gap => GalleryAnnotation::Cross {
            x,
            y,
            color,
            radius: ANNOTATION_CROSS_RADIUS,
            width: ANNOTATION_CROSS_WIDTH,
        },
    }
}

fn soft_topology_event_center_annotation(
    kind: SoftTopologyKind,
    x: f64,
    y: f64,
    color: [u8; 3],
) -> GalleryAnnotation {
    match kind {
        SoftTopologyKind::Junction => GalleryAnnotation::FilledCircle {
            x,
            y,
            radius: ANNOTATION_CIRCLE_RADIUS,
            color,
        },
        SoftTopologyKind::Continuation => GalleryAnnotation::Cross {
            x,
            y,
            color,
            radius: ANNOTATION_CROSS_RADIUS,
            width: ANNOTATION_CROSS_WIDTH,
        },
    }
}

fn topology_direction_length(kind: RidgeTopologyKind) -> f64 {
    match kind {
        RidgeTopologyKind::Ending => 10.0,
        RidgeTopologyKind::Bifurcation => 12.0,
        RidgeTopologyKind::Spur => 8.0,
        RidgeTopologyKind::Gap => 8.0,
    }
}

fn soft_topology_direction_length(kind: SoftTopologyKind) -> f64 {
    match kind {
        SoftTopologyKind::Continuation => 10.0,
        SoftTopologyKind::Junction => 12.0,
    }
}

pub(super) fn topology_orientation_field_annotations(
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
                color: ENDING,
                width: ANNOTATION_LINE_WIDTH,
            });
        }
    }
    annotations
}

pub(super) fn topology_anchor_descriptor_annotations(
    frame: &FrameInput,
    source: TopologyFeatureSource,
) -> Vec<GalleryAnnotation> {
    let descriptors = frame_topology_anchor_descriptors(std::slice::from_ref(frame), source);
    let mut annotations = Vec::new();
    for descriptor in &descriptors {
        let anchor_color = match descriptor.kind {
            TopologyAnchorKind::Ending => ENDING,
            TopologyAnchorKind::Bifurcation => BIFURCATION,
        };
        annotations.push(match descriptor.kind {
            TopologyAnchorKind::Bifurcation => GalleryAnnotation::FilledCircle {
                x: descriptor.x,
                y: descriptor.y,
                radius: ANNOTATION_CIRCLE_RADIUS,
                color: anchor_color,
            },
            TopologyAnchorKind::Ending => GalleryAnnotation::Cross {
                x: descriptor.x,
                y: descriptor.y,
                color: anchor_color,
                radius: ANNOTATION_CROSS_RADIUS,
                width: ANNOTATION_CROSS_WIDTH,
            },
        });
        for direction in &descriptor.branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: descriptor.x,
                y0: descriptor.y,
                x1: descriptor.x + direction.cos() * 12.0,
                y1: descriptor.y + direction.sin() * 12.0,
                color: anchor_color,
                width: ANNOTATION_ARROW_WIDTH,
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
                color: GAP,
                radius: ANNOTATION_CROSS_RADIUS,
                width: ANNOTATION_CROSS_WIDTH,
            });
            let angle = descriptor.reference_direction + cell.relative_orientation;
            annotations.push(GalleryAnnotation::Line {
                x0: sample_x - angle.cos() * 3.0,
                y0: sample_y - angle.sin() * 3.0,
                x1: sample_x + angle.cos() * 3.0,
                y1: sample_y + angle.sin() * 3.0,
                color: GAP,
                width: ANNOTATION_LINE_WIDTH,
            });
        }
    }
    annotations
}

pub(super) fn ridge_course_vector_annotations(frame: &FrameInput) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for sample in ridge_course_vectors(frame) {
        let half_length = 3.0;
        annotations.push(GalleryAnnotation::Line {
            x0: sample.x - sample.angle.cos() * half_length,
            y0: sample.y - sample.angle.sin() * half_length,
            x1: sample.x + sample.angle.cos() * half_length,
            y1: sample.y + sample.angle.sin() * half_length,
            color: RIDGE_COURSE,
            width: ANNOTATION_LINE_WIDTH,
        });
        annotations.push(GalleryAnnotation::Cross {
            x: sample.x,
            y: sample.y,
            color: RIDGE_SAMPLE,
            radius: ANNOTATION_CROSS_RADIUS,
            width: ANNOTATION_CROSS_WIDTH,
        });
    }
    annotations
}

pub(super) fn ridge_map_annotations(frame: &FrameInput) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for course in &frame.topology_ridge_map.courses {
        if ridge_map_course_is_boundary_artifact(frame, course) {
            continue;
        }
        for (segment_index, segment) in course.polyline.windows(2).enumerate() {
            let color = ridge_map_segment_color(course, segment_index);
            annotations.push(GalleryAnnotation::Line {
                x0: segment[0].x,
                y0: segment[0].y,
                x1: segment[1].x,
                y1: segment[1].y,
                color,
                width: if segment_is_inferred(course, segment_index) {
                    ANNOTATION_LINE_WIDTH
                } else {
                    ANNOTATION_LINE_WIDTH
                },
            });
        }
    }
    for node in &frame.topology_ridge_map.nodes {
        if ridge_map_node_is_boundary_artifact(frame, node.id) {
            continue;
        }
        let arms = ridge_map_node_arm_tangents(frame, node.id);
        let color = ridge_map_node_color(frame, node.id, node.kind, &arms);
        match node.kind {
            RidgeNodeKind::Junction => {
                let is_spur = ridge_map_junction_is_spur(frame, node.id, &arms);
                for arm in &arms {
                    if is_spur {
                        annotations.push(GalleryAnnotation::Line {
                            x0: node.position.x,
                            y0: node.position.y,
                            x1: node.position.x + arm.direction.cos() * 4.0,
                            y1: node.position.y + arm.direction.sin() * 4.0,
                            color,
                            width: ANNOTATION_LINE_WIDTH,
                        });
                    } else {
                        annotations.push(GalleryAnnotation::Arrow {
                            x0: node.position.x,
                            y0: node.position.y,
                            x1: node.position.x + arm.direction.cos() * 8.0,
                            y1: node.position.y + arm.direction.sin() * 8.0,
                            color,
                            width: ANNOTATION_ARROW_WIDTH,
                        });
                    }
                }
                annotations.push(GalleryAnnotation::FilledCircle {
                    x: node.position.x,
                    y: node.position.y,
                    radius: ANNOTATION_CIRCLE_RADIUS,
                    color,
                });
            }
            RidgeNodeKind::InterpolationAnchor | RidgeNodeKind::ProjectionAnchor => {
                annotations.push(GalleryAnnotation::Circle {
                    x: node.position.x,
                    y: node.position.y,
                    radius: ANNOTATION_CIRCLE_RADIUS,
                    color,
                    width: ANNOTATION_CIRCLE_WIDTH,
                });
                annotations.push(GalleryAnnotation::Cross {
                    x: node.position.x,
                    y: node.position.y,
                    color,
                    radius: ANNOTATION_CROSS_RADIUS,
                    width: ANNOTATION_CROSS_WIDTH,
                });
            }
            RidgeNodeKind::Endpoint => {
                annotations.push(GalleryAnnotation::FilledCircle {
                    x: node.position.x,
                    y: node.position.y,
                    radius: ANNOTATION_CIRCLE_RADIUS,
                    color,
                });
            }
            RidgeNodeKind::BoundaryExit => {
                annotations.push(GalleryAnnotation::Circle {
                    x: node.position.x,
                    y: node.position.y,
                    radius: ANNOTATION_CIRCLE_RADIUS,
                    color,
                    width: ANNOTATION_CIRCLE_WIDTH,
                });
            }
        }
    }
    annotations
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

fn ridge_map_segment_color(course: &RidgeCourse, segment_index: usize) -> [u8; 3] {
    if segment_is_inferred(course, segment_index) {
        return match course.kind {
            RidgeCourseKind::InterpolatedGap => RIDGE_INTERPOLATED,
            RidgeCourseKind::ObservedSkeleton => RIDGE_OBSERVED_INFERRED,
        };
    }
    match course.topology_role {
        RidgeTopologyRole::Core => RIDGE_COURSE,
        RidgeTopologyRole::Candidate => RIDGE_COURSE_CANDIDATE,
        RidgeTopologyRole::Excluded => RIDGE_COURSE_EXCLUDED,
    }
}

fn segment_is_inferred(course: &RidgeCourse, segment_index: usize) -> bool {
    course
        .evidence
        .sample_inferred
        .get(segment_index)
        .copied()
        .unwrap_or(false)
        || course
            .evidence
            .sample_inferred
            .get(segment_index + 1)
            .copied()
            .unwrap_or(false)
}

fn ridge_map_node_color(
    frame: &FrameInput,
    node_id: RidgeNodeId,
    kind: RidgeNodeKind,
    arms: &[finger_bio_core::RidgeCourseTangent],
) -> [u8; 3] {
    match kind {
        RidgeNodeKind::Endpoint => RIDGEMAP_ENDPOINT,
        RidgeNodeKind::Junction if ridge_map_junction_is_spur(frame, node_id, arms) => {
            RIDGEMAP_SPUR
        }
        RidgeNodeKind::Junction => RIDGEMAP_JUNCTION,
        RidgeNodeKind::BoundaryExit => RIDGEMAP_BOUNDARY_EXIT,
        RidgeNodeKind::InterpolationAnchor => RIDGEMAP_INTERPOLATION_ANCHOR,
        RidgeNodeKind::ProjectionAnchor => RIDGEMAP_PROJECTION_ANCHOR,
    }
}

fn ridge_map_junction_is_spur(
    frame: &FrameInput,
    node_id: RidgeNodeId,
    arms: &[finger_bio_core::RidgeCourseTangent],
) -> bool {
    const RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH: f64 = 7.0;
    arms.len() >= 3
        && arms
            .iter()
            .map(|arm| {
                ridge_map_sustained_arm_length(
                    frame,
                    node_id,
                    arm.course_id,
                    12.0,
                    RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH,
                )
            })
            .min_by(f64::total_cmp)
            .is_some_and(|min_length| min_length < RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH)
}

fn ridge_map_sustained_arm_length(
    frame: &FrameInput,
    start_node: RidgeNodeId,
    start_course: finger_bio_core::RidgeCourseId,
    target_length: f64,
    spur_arm_threshold: f64,
) -> f64 {
    let ridge_map = &frame.topology_ridge_map;
    let Some(course) = ridge_map.course(start_course) else {
        return 0.0;
    };
    let Some(initial_tangent) = course.tangent_from_node(start_node, target_length) else {
        return 0.0;
    };
    let mut total = course.length().min(target_length);
    if total >= target_length {
        return target_length;
    }
    let Some(mut current_node) = other_course_node(course.from, course.to, start_node) else {
        return total;
    };
    let mut previous_course = start_course;
    let mut direction = initial_tangent.direction;
    let mut visited = vec![start_course];
    while total < target_length
        && ridge_map_node_has_short_side_spur(
            frame,
            current_node,
            previous_course,
            spur_arm_threshold,
        )
    {
        let Some((next_course_id, next_node, next_direction, next_length)) =
            ridge_map_straightest_continuation(frame, current_node, previous_course, direction)
        else {
            break;
        };
        if visited.contains(&next_course_id) {
            break;
        }
        visited.push(next_course_id);
        total = (total + next_length).min(target_length);
        current_node = next_node;
        previous_course = next_course_id;
        direction = next_direction;
    }
    total
}

fn ridge_map_node_has_short_side_spur(
    frame: &FrameInput,
    node_id: RidgeNodeId,
    incoming_course: finger_bio_core::RidgeCourseId,
    spur_arm_threshold: f64,
) -> bool {
    let Some(node) = frame.topology_ridge_map.node(node_id) else {
        return false;
    };
    if node.kind != RidgeNodeKind::Junction {
        return false;
    }
    frame
        .topology_ridge_map
        .incident_courses(node_id)
        .into_iter()
        .filter(|course| course.id != incoming_course)
        .any(|course| course.length() < spur_arm_threshold)
}

fn ridge_map_straightest_continuation(
    frame: &FrameInput,
    node_id: RidgeNodeId,
    incoming_course: finger_bio_core::RidgeCourseId,
    direction: f64,
) -> Option<(finger_bio_core::RidgeCourseId, RidgeNodeId, f64, f64)> {
    const MAX_CONTINUATION_DIRECTION_ERROR: f64 = 60.0_f64.to_radians();
    const MIN_CONTINUATION_LENGTH: f64 = 7.0;
    frame
        .topology_ridge_map
        .incident_courses(node_id)
        .into_iter()
        .filter(|course| course.id != incoming_course)
        .filter(|course| course.length() >= MIN_CONTINUATION_LENGTH)
        .filter_map(|course| {
            let tangent = course.tangent_from_node(node_id, 12.0)?;
            let other = other_course_node(course.from, course.to, node_id)?;
            Some((
                course.id,
                other,
                tangent.direction,
                course.length(),
                angle_delta(direction, tangent.direction),
            ))
        })
        .filter(|candidate| candidate.4 <= MAX_CONTINUATION_DIRECTION_ERROR)
        .min_by(|left, right| left.4.total_cmp(&right.4))
        .map(|(course_id, node_id, direction, length, _)| (course_id, node_id, direction, length))
}

fn other_course_node(
    from: RidgeNodeId,
    to: RidgeNodeId,
    node_id: RidgeNodeId,
) -> Option<RidgeNodeId> {
    if from == node_id {
        Some(to)
    } else if to == node_id {
        Some(from)
    } else {
        None
    }
}

fn angle_delta(first: f64, second: f64) -> f64 {
    let delta = (first - second + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
        - std::f64::consts::PI;
    delta.abs()
}
