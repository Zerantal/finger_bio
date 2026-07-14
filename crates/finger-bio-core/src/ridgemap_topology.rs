use std::f64::consts::PI;

use crate::{
    ImageDimensions, RidgeCourseId, RidgeEndpointClass, RidgeMap, RidgeNodeId, RidgeNodeKind,
    RidgePoint, RidgeTopologyEndpoint, RidgeTopologyEvent, RidgeTopologyKind, SoftTopologyEvent,
    SoftTopologyKind,
};

const GRAPH_ARM_TRACE_DISTANCE: f64 = 12.0;
const RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH: f64 = 7.0;
const RIDGEMAP_ENDPOINT_NEAR_BOUNDARY_DISTANCE: f64 = 5.0;
const RIDGEMAP_ENDPOINT_MIN_COURSE_LENGTH: f64 = 7.0;
const RIDGEMAP_ENDPOINT_MIN_CONFIDENCE: f64 = 0.35;
const RIDGEMAP_JUNCTION_NEAR_BOUNDARY_DISTANCE: f64 = 5.0;
const RIDGEMAP_JUNCTION_MIN_CONFIDENCE: f64 = 0.05;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeMapTopologyDiagnosticStatus {
    Accepted,
    Candidate,
    Rejected,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeMapTopologyDiagnosticReason {
    AcceptedBifurcation,
    CandidateSpur,
    ShortArm,
    NearBoundary,
    InvalidGeometry,
    LowConfidence,
    InsufficientSustainedBranches,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RidgeMapTopologyDiagnostic {
    pub node_id: RidgeNodeId,
    pub status: RidgeMapTopologyDiagnosticStatus,
    pub reason: RidgeMapTopologyDiagnosticReason,
    pub x: f64,
    pub y: f64,
    pub confidence: f64,
    pub boundary_distance: f64,
    pub incident_courses: usize,
    pub arm_count: usize,
    pub min_sustained_arm_length: f64,
    pub directions: Vec<f64>,
}

#[must_use]
pub fn ridgemap_derived_topology(
    ridge_map: &RidgeMap,
    dimensions: ImageDimensions,
) -> Vec<RidgeTopologyEvent> {
    let mut events = Vec::new();
    for node in &ridge_map.nodes {
        if node.kind != RidgeNodeKind::Junction {
            continue;
        }
        let arms = ridge_map
            .incident_courses(node.id)
            .into_iter()
            .filter_map(|course| course.tangent_from_node(node.id, GRAPH_ARM_TRACE_DISTANCE))
            .collect::<Vec<_>>();
        if arms.len() < 3 {
            continue;
        }
        let min_arm_length = arms
            .iter()
            .map(|arm| {
                ridge_map_sustained_arm_length(
                    ridge_map,
                    node.id,
                    arm.course_id,
                    GRAPH_ARM_TRACE_DISTANCE,
                    RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH,
                )
            })
            .min_by(f64::total_cmp)
            .unwrap_or(0.0);
        let confidence = arms
            .iter()
            .map(|arm| arm.confidence)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0)
            * node.confidence.max(0.0);
        let boundary_distance = node
            .position
            .x
            .min(node.position.y)
            .min((dimensions.width.saturating_sub(1)) as f64 - node.position.x)
            .min((dimensions.height.saturating_sub(1)) as f64 - node.position.y);
        events.push(RidgeTopologyEvent {
            kind: if min_arm_length >= RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH {
                RidgeTopologyKind::Bifurcation
            } else {
                RidgeTopologyKind::Spur
            },
            x: node.position.x,
            y: node.position.y,
            other_x: None,
            other_y: None,
            confidence,
            boundary_distance,
            directions: arms.iter().map(|arm| arm.direction).collect(),
            gap_length: None,
        });
    }
    events.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
    });
    events
}

#[must_use]
pub fn ridgemap_topology_diagnostics(
    ridge_map: &RidgeMap,
    dimensions: ImageDimensions,
) -> Vec<RidgeMapTopologyDiagnostic> {
    let mut diagnostics = Vec::new();
    for node in &ridge_map.nodes {
        if node.kind != RidgeNodeKind::Junction {
            continue;
        }
        let incident_courses = ridge_map.incident_courses(node.id);
        let arms = incident_courses
            .iter()
            .filter_map(|course| course.tangent_from_node(node.id, GRAPH_ARM_TRACE_DISTANCE))
            .collect::<Vec<_>>();
        let confidence = arms
            .iter()
            .map(|arm| arm.confidence)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0)
            * node.confidence.max(0.0);
        let boundary_distance =
            endpoint_boundary_distance(node.position.x, node.position.y, dimensions);
        let min_sustained_arm_length = arms
            .iter()
            .map(|arm| {
                ridge_map_sustained_arm_length(
                    ridge_map,
                    node.id,
                    arm.course_id,
                    GRAPH_ARM_TRACE_DISTANCE,
                    RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH,
                )
            })
            .min_by(f64::total_cmp)
            .unwrap_or(0.0);
        let directions = arms.iter().map(|arm| arm.direction).collect::<Vec<_>>();
        let (status, reason) = ridgemap_junction_diagnostic_decision(
            arms.len(),
            confidence,
            boundary_distance,
            min_sustained_arm_length,
            &directions,
        );
        diagnostics.push(RidgeMapTopologyDiagnostic {
            node_id: node.id,
            status,
            reason,
            x: node.position.x,
            y: node.position.y,
            confidence,
            boundary_distance,
            incident_courses: incident_courses.len(),
            arm_count: arms.len(),
            min_sustained_arm_length,
            directions,
        });
    }
    diagnostics.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
    });
    diagnostics
}

fn ridgemap_junction_diagnostic_decision(
    arm_count: usize,
    confidence: f64,
    boundary_distance: f64,
    min_sustained_arm_length: f64,
    directions: &[f64],
) -> (
    RidgeMapTopologyDiagnosticStatus,
    RidgeMapTopologyDiagnosticReason,
) {
    if arm_count < 3 {
        return (
            RidgeMapTopologyDiagnosticStatus::Rejected,
            RidgeMapTopologyDiagnosticReason::InsufficientSustainedBranches,
        );
    }
    if confidence < RIDGEMAP_JUNCTION_MIN_CONFIDENCE {
        return (
            RidgeMapTopologyDiagnosticStatus::Rejected,
            RidgeMapTopologyDiagnosticReason::LowConfidence,
        );
    }
    if !ridgemap_junction_geometry_valid(directions) {
        return (
            RidgeMapTopologyDiagnosticStatus::Rejected,
            RidgeMapTopologyDiagnosticReason::InvalidGeometry,
        );
    }
    if boundary_distance <= RIDGEMAP_JUNCTION_NEAR_BOUNDARY_DISTANCE {
        return (
            RidgeMapTopologyDiagnosticStatus::Candidate,
            RidgeMapTopologyDiagnosticReason::NearBoundary,
        );
    }
    if min_sustained_arm_length < RIDGEMAP_HARD_JUNCTION_MIN_ARM_LENGTH {
        return (
            RidgeMapTopologyDiagnosticStatus::Candidate,
            RidgeMapTopologyDiagnosticReason::ShortArm,
        );
    }
    (
        RidgeMapTopologyDiagnosticStatus::Accepted,
        RidgeMapTopologyDiagnosticReason::AcceptedBifurcation,
    )
}

fn ridgemap_junction_geometry_valid(directions: &[f64]) -> bool {
    const MIN_SPLIT_ANGLE: f64 = 12.0_f64.to_radians();
    const MAX_SPLIT_ANGLE: f64 = 170.0_f64.to_radians();
    if directions.len() < 3 {
        return false;
    }
    for first in 0..directions.len() {
        for second in first + 1..directions.len() {
            let split = directional_angle_error(directions[first], directions[second]);
            if (MIN_SPLIT_ANGLE..=MAX_SPLIT_ANGLE).contains(&split) {
                return true;
            }
        }
    }
    false
}

#[must_use]
pub fn ridgemap_derived_endpoints(
    ridge_map: &RidgeMap,
    dimensions: ImageDimensions,
) -> Vec<RidgeTopologyEndpoint> {
    let mut endpoints = Vec::new();
    for node in &ridge_map.nodes {
        if !matches!(
            node.kind,
            RidgeNodeKind::Endpoint | RidgeNodeKind::BoundaryExit
        ) {
            continue;
        }
        let incident = ridge_map.incident_courses(node.id);
        let Some(course) = incident.first() else {
            continue;
        };
        let Some(arm) = course.tangent_from_node(node.id, GRAPH_ARM_TRACE_DISTANCE) else {
            continue;
        };
        let confidence = arm.confidence * node.confidence.max(0.0);
        endpoints.push(RidgeTopologyEndpoint {
            x: node.position.x,
            y: node.position.y,
            outward_direction: wrap_angle(arm.direction + PI),
            confidence,
            class: ridgemap_endpoint_class(
                node.kind,
                node.position.x,
                node.position.y,
                dimensions,
                course.length(),
                confidence,
            ),
        });
    }
    endpoints.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
    });
    endpoints
}

#[must_use]
pub fn ridgemap_derived_soft_topology(
    ridge_map: &RidgeMap,
    endpoints: &[RidgeTopologyEndpoint],
) -> Vec<SoftTopologyEvent> {
    let mut events = Vec::new();
    events.extend(ridgemap_endpoint_continuations(endpoints));
    events.extend(ridgemap_endpoint_projected_junctions(ridge_map, endpoints));
    suppress_nearby_ridgemap_soft_events(events, 4.0)
}

fn ridgemap_endpoint_continuations(endpoints: &[RidgeTopologyEndpoint]) -> Vec<SoftTopologyEvent> {
    const MAX_ENDPOINTS: usize = 32;
    const MIN_DISTANCE: f64 = 2.0;
    const MAX_DISTANCE: f64 = 12.0;
    const MAX_DIRECTION_ERROR: f64 = 35.0_f64.to_radians();

    let mut candidates = endpoints.iter().collect::<Vec<_>>();
    candidates.sort_by(|left, right| right.confidence.total_cmp(&left.confidence));
    candidates.truncate(MAX_ENDPOINTS);
    let mut events = Vec::new();
    for first in 0..candidates.len() {
        for second in first + 1..candidates.len() {
            let a = candidates[first];
            let b = candidates[second];
            if a.class == RidgeEndpointClass::BorderTruncated
                && b.class == RidgeEndpointClass::BorderTruncated
            {
                continue;
            }
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let distance = dx.hypot(dy);
            if !(MIN_DISTANCE..=MAX_DISTANCE).contains(&distance) {
                continue;
            }
            let direction = dy.atan2(dx);
            let first_error = directional_angle_error(a.outward_direction, direction);
            let second_error =
                directional_angle_error(b.outward_direction, wrap_angle(direction + PI));
            if first_error > MAX_DIRECTION_ERROR || second_error > MAX_DIRECTION_ERROR {
                continue;
            }
            let alignment: f64 = 1.0 - (first_error + second_error) / (2.0 * MAX_DIRECTION_ERROR);
            let class_weight = endpoint_soft_weight(a.class).min(endpoint_soft_weight(b.class));
            events.push(SoftTopologyEvent {
                kind: SoftTopologyKind::Continuation,
                x: a.x,
                y: a.y,
                other_x: Some(b.x),
                other_y: Some(b.y),
                confidence: a.confidence.min(b.confidence) * alignment.max(0.0) * class_weight,
                directions: vec![a.outward_direction, b.outward_direction],
                length: distance,
                uncertainty_fraction: 1.0 - class_weight,
            });
        }
    }
    events
}

fn ridgemap_endpoint_projected_junctions(
    ridge_map: &RidgeMap,
    endpoints: &[RidgeTopologyEndpoint],
) -> Vec<SoftTopologyEvent> {
    const MAX_ENDPOINTS: usize = 40;
    const MIN_DISTANCE: f64 = 3.0;
    const MAX_DISTANCE: f64 = 24.0;
    const MAX_RAY_OFFSET: f64 = 2.75;
    const MAX_DIRECTION_ERROR: f64 = 35.0_f64.to_radians();
    const MIN_CONFIDENCE: f64 = 0.04;

    let mut candidates = endpoints.iter().collect::<Vec<_>>();
    candidates.sort_by(|left, right| right.confidence.total_cmp(&left.confidence));
    candidates.truncate(MAX_ENDPOINTS);
    let mut events = Vec::new();
    for endpoint in candidates {
        let Some((point, course_direction, distance, offset)) = first_projected_course_hit(
            ridge_map,
            endpoint,
            MIN_DISTANCE,
            MAX_DISTANCE,
            MAX_RAY_OFFSET,
        ) else {
            continue;
        };
        let branch_direction = (endpoint.y - point.y).atan2(endpoint.x - point.x);
        let endpoint_alignment = 1.0
            - directional_angle_error(
                endpoint.outward_direction,
                wrap_angle(branch_direction + PI),
            ) / MAX_DIRECTION_ERROR;
        if endpoint_alignment <= 0.0 {
            continue;
        }
        let confidence = endpoint.confidence
            * endpoint_alignment
            * (1.0 - offset / MAX_RAY_OFFSET).max(0.0)
            * endpoint_soft_weight(endpoint.class);
        if confidence < MIN_CONFIDENCE {
            continue;
        }
        events.push(SoftTopologyEvent {
            kind: SoftTopologyKind::Junction,
            x: point.x,
            y: point.y,
            other_x: Some(endpoint.x),
            other_y: Some(endpoint.y),
            confidence,
            directions: vec![
                branch_direction,
                course_direction,
                wrap_angle(course_direction + PI),
            ],
            length: distance,
            uncertainty_fraction: 1.0 - endpoint_soft_weight(endpoint.class),
        });
    }
    events
}

fn endpoint_soft_weight(class: RidgeEndpointClass) -> f64 {
    match class {
        RidgeEndpointClass::Ordinary => 0.75,
        RidgeEndpointClass::BorderTruncated => 0.45,
        RidgeEndpointClass::UncertaintyTruncated => 0.55,
    }
}

fn first_projected_course_hit(
    ridge_map: &RidgeMap,
    endpoint: &RidgeTopologyEndpoint,
    min_distance: f64,
    max_distance: f64,
    max_offset: f64,
) -> Option<(RidgePoint, f64, f64, f64)> {
    let ray_direction = endpoint.outward_direction;
    let ray = RidgePoint::new(ray_direction.cos(), ray_direction.sin());
    ridge_map
        .courses
        .iter()
        .filter_map(|course| {
            let mut best = None;
            for segment in course.polyline.windows(2) {
                let Some((point, along, offset)) =
                    ray_segment_projection(endpoint.x, endpoint.y, ray, segment[0], segment[1])
                else {
                    continue;
                };
                if !(min_distance..=max_distance).contains(&along) || offset > max_offset {
                    continue;
                }
                let course_direction =
                    (segment[1].y - segment[0].y).atan2(segment[1].x - segment[0].x);
                let candidate = (point, course_direction, along, offset);
                if best
                    .as_ref()
                    .is_none_or(|current: &(RidgePoint, f64, f64, f64)| along < current.2)
                {
                    best = Some(candidate);
                }
            }
            best
        })
        .min_by(|left, right| left.2.total_cmp(&right.2))
}

fn ray_segment_projection(
    origin_x: f64,
    origin_y: f64,
    ray: RidgePoint,
    a: RidgePoint,
    b: RidgePoint,
) -> Option<(RidgePoint, f64, f64)> {
    let ab = RidgePoint::new(b.x - a.x, b.y - a.y);
    let len2 = ab.x * ab.x + ab.y * ab.y;
    if len2 <= f64::EPSILON {
        return None;
    }
    let ao = RidgePoint::new(origin_x - a.x, origin_y - a.y);
    let t = ((ao.x * ab.x + ao.y * ab.y) / len2).clamp(0.0, 1.0);
    let point = RidgePoint::new(a.x + ab.x * t, a.y + ab.y * t);
    let dx = point.x - origin_x;
    let dy = point.y - origin_y;
    let along = dx * ray.x + dy * ray.y;
    if along <= 0.0 {
        return None;
    }
    let closest_on_ray = RidgePoint::new(origin_x + ray.x * along, origin_y + ray.y * along);
    let offset = point.distance_to(closest_on_ray);
    Some((point, along, offset))
}

fn suppress_nearby_ridgemap_soft_events(
    mut events: Vec<SoftTopologyEvent>,
    radius: f64,
) -> Vec<SoftTopologyEvent> {
    events.sort_by(|left, right| right.confidence.total_cmp(&left.confidence));
    let mut retained: Vec<SoftTopologyEvent> = Vec::new();
    for event in events {
        if retained
            .iter()
            .any(|other| (other.x - event.x).hypot(other.y - event.y) <= radius)
        {
            continue;
        }
        retained.push(event);
    }
    retained.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
    });
    retained
}

fn ridgemap_endpoint_class(
    node_kind: RidgeNodeKind,
    x: f64,
    y: f64,
    dimensions: ImageDimensions,
    course_length: f64,
    confidence: f64,
) -> RidgeEndpointClass {
    if node_kind == RidgeNodeKind::BoundaryExit {
        return RidgeEndpointClass::BorderTruncated;
    }
    if endpoint_boundary_distance(x, y, dimensions) <= RIDGEMAP_ENDPOINT_NEAR_BOUNDARY_DISTANCE
        || course_length < RIDGEMAP_ENDPOINT_MIN_COURSE_LENGTH
        || confidence < RIDGEMAP_ENDPOINT_MIN_CONFIDENCE
    {
        return RidgeEndpointClass::UncertaintyTruncated;
    }
    RidgeEndpointClass::Ordinary
}

fn endpoint_boundary_distance(x: f64, y: f64, dimensions: ImageDimensions) -> f64 {
    x.min(y)
        .min((dimensions.width.saturating_sub(1)) as f64 - x)
        .min((dimensions.height.saturating_sub(1)) as f64 - y)
}

fn ridge_map_sustained_arm_length(
    ridge_map: &RidgeMap,
    start_node: RidgeNodeId,
    start_course: RidgeCourseId,
    target_length: f64,
    spur_arm_threshold: f64,
) -> f64 {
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
            ridge_map,
            current_node,
            previous_course,
            spur_arm_threshold,
        )
    {
        let Some((next_course_id, next_node, next_direction, next_length)) =
            ridge_map_straightest_continuation(ridge_map, current_node, previous_course, direction)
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
    ridge_map: &RidgeMap,
    node_id: RidgeNodeId,
    incoming_course: RidgeCourseId,
    spur_arm_threshold: f64,
) -> bool {
    let Some(node) = ridge_map.node(node_id) else {
        return false;
    };
    if node.kind != RidgeNodeKind::Junction {
        return false;
    }
    ridge_map
        .incident_courses(node_id)
        .into_iter()
        .filter(|course| course.id != incoming_course)
        .any(|course| course.length() < spur_arm_threshold)
}

fn ridge_map_straightest_continuation(
    ridge_map: &RidgeMap,
    node_id: RidgeNodeId,
    incoming_course: RidgeCourseId,
    direction: f64,
) -> Option<(RidgeCourseId, RidgeNodeId, f64, f64)> {
    const MAX_CONTINUATION_DIRECTION_ERROR: f64 = 60.0_f64.to_radians();
    const MIN_CONTINUATION_LENGTH: f64 = 7.0;
    ridge_map
        .incident_courses(node_id)
        .into_iter()
        .filter(|course| course.id != incoming_course)
        .filter(|course| course.length() >= MIN_CONTINUATION_LENGTH)
        .filter_map(|course| {
            let tangent = course.tangent_from_node(node_id, GRAPH_ARM_TRACE_DISTANCE)?;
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
    let delta = (first - second + PI).rem_euclid(2.0 * PI) - PI;
    delta.abs()
}

fn directional_angle_error(first: f64, second: f64) -> f64 {
    angle_delta(first, second)
}

fn wrap_angle(angle: f64) -> f64 {
    (angle + PI).rem_euclid(2.0 * PI) - PI
}
