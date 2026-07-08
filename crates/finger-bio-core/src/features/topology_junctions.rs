use std::collections::{HashSet, VecDeque};
use std::f64::consts::PI;

use super::skeleton::{neighbor_indexes, pixel_step_length, skeleton_degrees};
use super::topology::{topology_boundary_distance, topology_contact_support};
use super::{
    RidgeTopologyEvent, RidgeTopologyKind, TopologyJunctionRejection,
    TopologyJunctionRejectionReason, directional_angle_error, wrap_angle,
};

#[derive(Clone, Copy)]
pub(in crate::features) struct SkeletonBranch {
    pub(in crate::features) direction: f64,
    pub(in crate::features) length: f64,
    pub(in crate::features) reaches_edge: bool,
}

#[derive(Clone)]
struct RidgeCourse {
    start: usize,
    end: usize,
    pixels: Vec<usize>,
    length: f64,
}

#[derive(Clone)]
struct CourseEndpoint {
    course_index: usize,
    at_start: bool,
    index: usize,
    degree: usize,
}

#[derive(Clone)]
struct GraphCourseBranch {
    branch: SkeletonBranch,
    samples: Vec<usize>,
}

pub(in crate::features) fn topology_bifurcation_events(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> Vec<RidgeTopologyEvent> {
    let (events, _) = topology_bifurcation_analysis(
        skeleton,
        ridge_confidence,
        width,
        height,
        allow_edge_branches,
    );
    events
}

pub(in crate::features) fn topology_bifurcation_analysis(
    skeleton: &[bool],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> (Vec<RidgeTopologyEvent>, Vec<TopologyJunctionRejection>) {
    topology_course_graph_bifurcation_analysis(
        skeleton,
        contact_confidence,
        width,
        height,
        allow_edge_branches,
    )
}

pub(in crate::features) fn topology_missing_skeleton_junctions(
    skeleton: &[bool],
    search_mask: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    hard_candidates: &[RidgeTopologyEvent],
) -> (Vec<RidgeTopologyEvent>, Vec<TopologyJunctionRejection>) {
    const SEARCH_RADIUS: f64 = 4.5;
    const MIN_BRANCH_LENGTH: f64 = 4.0;
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BOUNDARY_DISTANCE: f64 = 5.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.60;
    let mut candidates = Vec::new();
    for y in 2..height.saturating_sub(2) {
        for x in 2..width.saturating_sub(2) {
            let seed = y * width + x;
            if skeleton[seed] || !search_mask[seed] {
                continue;
            }
            if mask_transition_count(search_mask, width, x, y) < 3 {
                continue;
            }
            if ridge_confidence[seed] < MIN_FOREGROUND_CONFIDENCE {
                continue;
            }
            if hard_candidates
                .iter()
                .any(|event| (event.x - x as f64).hypot(event.y - y as f64) <= SEARCH_RADIUS)
            {
                continue;
            }
            let boundary_distance =
                topology_boundary_distance(contact_confidence, width, height, x, y, 10);
            if boundary_distance < MIN_BOUNDARY_DISTANCE {
                continue;
            }
            let contact_support =
                topology_contact_support(contact_confidence, width, height, x, y, 4);
            if contact_support < MIN_CONTACT_SUPPORT {
                continue;
            }
            let mut branches =
                converging_skeleton_branches(skeleton, width, height, seed, SEARCH_RADIUS);
            deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
            let sustained_branches = branches
                .iter()
                .copied()
                .filter(|branch| branch.length >= MIN_BRANCH_LENGTH)
                .collect::<Vec<_>>();
            if sustained_branches.len() < 3 {
                continue;
            }
            let Some(directions) = topology_bifurcation_signature(&sustained_branches) else {
                continue;
            };
            let topology_support = branch_topology_support(&sustained_branches);
            if topology_support < MIN_TOPOLOGY_SUPPORT {
                continue;
            }
            candidates.push((
                topology_support,
                RidgeTopologyEvent {
                    kind: RidgeTopologyKind::Bifurcation,
                    x: x as f64,
                    y: y as f64,
                    other_x: None,
                    other_y: None,
                    confidence: topology_support,
                    boundary_distance,
                    directions,
                    gap_length: Some(SEARCH_RADIUS),
                },
                topology_junction_rejection_from_branches(
                    TopologyJunctionRejectionReason::MissingSkeletonJunction,
                    seed,
                    seed,
                    width,
                    topology_support,
                    ridge_confidence[seed],
                    boundary_distance,
                    &branches,
                    &sustained_branches,
                ),
            ));
        }
    }
    append_border_truncated_junctions(
        skeleton,
        search_mask,
        ridge_confidence,
        contact_confidence,
        width,
        height,
        hard_candidates,
        &mut candidates,
    );
    append_small_gap_junctions(
        skeleton,
        search_mask,
        ridge_confidence,
        contact_confidence,
        width,
        height,
        hard_candidates,
        &mut candidates,
    );
    candidates.sort_by(|left, right| right.0.total_cmp(&left.0));
    let mut events = Vec::new();
    let mut rejections = Vec::new();
    for (_, event, rejection) in candidates {
        if events.iter().any(|other: &RidgeTopologyEvent| {
            (other.x - event.x).hypot(other.y - event.y) <= SEARCH_RADIUS
        }) {
            continue;
        }
        events.push(event);
        rejections.push(rejection);
    }
    events.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
    });
    rejections.sort_by(|left, right| {
        left.seed_y
            .total_cmp(&right.seed_y)
            .then_with(|| left.seed_x.total_cmp(&right.seed_x))
    });
    (events, rejections)
}

#[allow(clippy::too_many_arguments)]
fn append_small_gap_junctions(
    skeleton: &[bool],
    search_mask: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    hard_candidates: &[RidgeTopologyEvent],
    candidates: &mut Vec<(f64, RidgeTopologyEvent, TopologyJunctionRejection)>,
) {
    const MIN_BRANCH_LENGTH: f64 = 4.0;
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BOUNDARY_DISTANCE: f64 = 5.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.60;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let seed = y * width + x;
            if skeleton[seed] {
                continue;
            }
            if !search_mask[seed] && !nearby_mask_support(search_mask, width, height, x, y, 1) {
                continue;
            }
            if ridge_confidence[seed] < MIN_FOREGROUND_CONFIDENCE {
                continue;
            }
            if hard_candidates
                .iter()
                .any(|event| (event.x - x as f64).hypot(event.y - y as f64) <= 4.0)
            {
                continue;
            }
            let mut branches = adjacent_gap_branches(skeleton, width, height, seed);
            deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
            let sustained_branches = branches
                .iter()
                .copied()
                .filter(|branch| branch.length >= MIN_BRANCH_LENGTH)
                .collect::<Vec<_>>();
            if sustained_branches.len() < 3 {
                continue;
            }
            let Some(directions) = topology_bifurcation_signature(&sustained_branches) else {
                continue;
            };
            let topology_support = branch_topology_support(&sustained_branches);
            if topology_support < MIN_TOPOLOGY_SUPPORT {
                continue;
            }
            let boundary_distance =
                topology_boundary_distance(contact_confidence, width, height, x, y, 10);
            let contact_support =
                topology_contact_support(contact_confidence, width, height, x, y, 4);
            if boundary_distance < MIN_BOUNDARY_DISTANCE || contact_support < MIN_CONTACT_SUPPORT {
                continue;
            }
            candidates.push((
                topology_support,
                RidgeTopologyEvent {
                    kind: RidgeTopologyKind::Bifurcation,
                    x: x as f64,
                    y: y as f64,
                    other_x: None,
                    other_y: None,
                    confidence: topology_support,
                    boundary_distance,
                    directions,
                    gap_length: Some(1.0),
                },
                topology_junction_rejection_from_branches(
                    TopologyJunctionRejectionReason::MissingSkeletonJunction,
                    seed,
                    seed,
                    width,
                    topology_support,
                    ridge_confidence[seed],
                    boundary_distance,
                    &branches,
                    &sustained_branches,
                ),
            ));
        }
    }
}

fn adjacent_gap_branches(
    skeleton: &[bool],
    width: usize,
    height: usize,
    anchor: usize,
) -> Vec<SkeletonBranch> {
    let mut branches = Vec::new();
    for neighbor in neighbor_indexes(width, height, anchor % width, anchor / width)
        .into_iter()
        .filter(|neighbor| skeleton[*neighbor])
    {
        if let Some(branch) =
            trace_converging_branch_from_anchor(skeleton, width, height, anchor, neighbor)
        {
            branches.push(branch);
        }
    }
    branches.sort_by(|left, right| right.length.total_cmp(&left.length));
    branches
}

#[allow(clippy::too_many_arguments)]
fn append_border_truncated_junctions(
    skeleton: &[bool],
    search_mask: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    hard_candidates: &[RidgeTopologyEvent],
    candidates: &mut Vec<(f64, RidgeTopologyEvent, TopologyJunctionRejection)>,
) {
    const SEARCH_RADIUS: f64 = 5.0;
    const MIN_BRANCH_LENGTH: f64 = 4.0;
    const MIN_VISIBLE_SUPPORT: f64 = 0.35;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    for y in 1..height - 1 {
        for x in [1, 2, width - 3, width - 2] {
            append_border_truncated_junction_candidate(
                skeleton,
                search_mask,
                ridge_confidence,
                contact_confidence,
                width,
                height,
                hard_candidates,
                candidates,
                x,
                y,
                SEARCH_RADIUS,
                MIN_BRANCH_LENGTH,
                MIN_VISIBLE_SUPPORT,
                MIN_FOREGROUND_CONFIDENCE,
            );
        }
    }
    for x in 1..width - 1 {
        for y in [1, 2, height - 3, height - 2] {
            append_border_truncated_junction_candidate(
                skeleton,
                search_mask,
                ridge_confidence,
                contact_confidence,
                width,
                height,
                hard_candidates,
                candidates,
                x,
                y,
                SEARCH_RADIUS,
                MIN_BRANCH_LENGTH,
                MIN_VISIBLE_SUPPORT,
                MIN_FOREGROUND_CONFIDENCE,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_border_truncated_junction_candidate(
    skeleton: &[bool],
    search_mask: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    hard_candidates: &[RidgeTopologyEvent],
    candidates: &mut Vec<(f64, RidgeTopologyEvent, TopologyJunctionRejection)>,
    x: usize,
    y: usize,
    search_radius: f64,
    min_branch_length: f64,
    min_visible_support: f64,
    min_foreground_confidence: f64,
) {
    let seed = y * width + x;
    if skeleton[seed] || ridge_confidence[seed] < min_foreground_confidence {
        return;
    }
    if !nearby_mask_support(search_mask, width, height, x, y, 2) {
        return;
    }
    if hard_candidates
        .iter()
        .any(|event| (event.x - x as f64).hypot(event.y - y as f64) <= search_radius)
    {
        return;
    }
    let boundary_distance = topology_boundary_distance(contact_confidence, width, height, x, y, 10);
    if boundary_distance > 4.0 {
        return;
    }
    let mut branches = converging_skeleton_branches(skeleton, width, height, seed, search_radius);
    deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
    let sustained_branches = branches
        .iter()
        .copied()
        .filter(|branch| branch.length >= min_branch_length)
        .collect::<Vec<_>>();
    if sustained_branches.len() < 2 {
        return;
    }
    let mut directions = sustained_branches
        .iter()
        .take(2)
        .map(|branch| branch.direction)
        .collect::<Vec<_>>();
    let implied = border_outward_direction(x, y, width, height);
    if directions
        .iter()
        .all(|direction| directional_angle_error(*direction, implied) > 20.0_f64.to_radians())
    {
        directions.push(implied);
    }
    if directions.len() < 3 {
        return;
    }
    let support = visible_branch_support(&sustained_branches);
    if support < min_visible_support {
        return;
    }
    candidates.push((
        support,
        RidgeTopologyEvent {
            kind: RidgeTopologyKind::Bifurcation,
            x: x as f64,
            y: y as f64,
            other_x: None,
            other_y: None,
            confidence: support,
            boundary_distance,
            directions,
            gap_length: Some(search_radius),
        },
        topology_junction_rejection_from_branches(
            TopologyJunctionRejectionReason::BorderTruncatedJunction,
            seed,
            seed,
            width,
            support,
            ridge_confidence[seed],
            boundary_distance,
            &branches,
            &sustained_branches,
        ),
    ));
}

fn nearby_mask_support(
    mask: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    radius: usize,
) -> bool {
    for yy in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
        for xx in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
            if mask[yy * width + xx] {
                return true;
            }
        }
    }
    false
}

fn visible_branch_support(sustained_branches: &[SkeletonBranch]) -> f64 {
    let mut lengths = sustained_branches
        .iter()
        .map(|branch| branch.length.min(10.0) / 10.0)
        .collect::<Vec<_>>();
    lengths.sort_by(|left, right| right.total_cmp(left));
    lengths.iter().take(2).sum::<f64>() / 2.0
}

fn border_outward_direction(x: usize, y: usize, width: usize, height: usize) -> f64 {
    let left = x;
    let right = width - 1 - x;
    let top = y;
    let bottom = height - 1 - y;
    let min_distance = left.min(right).min(top).min(bottom);
    if min_distance == left {
        PI
    } else if min_distance == right {
        0.0
    } else if min_distance == top {
        -PI / 2.0
    } else {
        PI / 2.0
    }
}

fn mask_transition_count(mask: &[bool], width: usize, x: usize, y: usize) -> usize {
    let ring = [
        mask[(y - 1) * width + x - 1],
        mask[(y - 1) * width + x],
        mask[(y - 1) * width + x + 1],
        mask[y * width + x + 1],
        mask[(y + 1) * width + x + 1],
        mask[(y + 1) * width + x],
        mask[(y + 1) * width + x - 1],
        mask[y * width + x - 1],
    ];
    let mut transitions = 0;
    for index in 0..ring.len() {
        if ring[index] != ring[(index + 1) % ring.len()] {
            transitions += 1;
        }
    }
    transitions / 2
}

fn topology_course_graph_bifurcation_analysis(
    skeleton: &[bool],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> (Vec<RidgeTopologyEvent>, Vec<TopologyJunctionRejection>) {
    const ENDPOINT_CLUSTER_RADIUS: f64 = 2.25;
    const NODE_ABSORB_LENGTH: f64 = 6.0;
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BRANCH_LENGTH: f64 = 3.0;
    const MIN_BOUNDARY_DISTANCE: f64 = 6.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.65;

    let degrees = skeleton_degrees(skeleton, width, height);
    let courses = ridge_courses_from_skeleton(skeleton, &degrees, width, height);
    if courses.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let endpoints = course_endpoints(&courses, &degrees);
    let endpoint_clusters = cluster_course_endpoints(&endpoints, width, ENDPOINT_CLUSTER_RADIUS);
    let mut events = Vec::new();
    let mut rejections = Vec::new();
    for cluster in endpoint_clusters {
        for absorb_length in [0.0, NODE_ABSORB_LENGTH] {
            let cluster = expand_course_endpoint_cluster(
                &courses,
                &endpoints,
                &cluster,
                width,
                ENDPOINT_CLUSTER_RADIUS,
                absorb_length,
            );
            let touches_true_junction = cluster
                .iter()
                .any(|endpoint_index| endpoints[*endpoint_index].degree >= 3);
            if cluster.len() < 3 || !touches_true_junction {
                continue;
            }
            let Some((raw_anchor_x, raw_anchor_y, mut graph_branches)) =
                course_endpoint_cluster_geometry(&courses, &endpoints, &cluster, width, height)
            else {
                continue;
            };
            deduplicate_graph_branch_directions(&mut graph_branches, 15.0_f64.to_radians());
            let raw_branches = graph_branches
                .iter()
                .map(|graph_branch| graph_branch.branch)
                .collect::<Vec<_>>();
            let sustained_graph_branches = graph_branches
                .iter()
                .filter(|graph_branch| {
                    graph_branch.branch.length >= MIN_BRANCH_LENGTH
                        || (allow_edge_branches && graph_branch.branch.reaches_edge)
                })
                .cloned()
                .collect::<Vec<_>>();
            let sustained_branches = sustained_graph_branches
                .iter()
                .map(|graph_branch| graph_branch.branch)
                .collect::<Vec<_>>();
            if sustained_branches.len() < 3 {
                continue;
            }
            let signature = topology_bifurcation_signature_indexed(&sustained_branches);
            if signature.is_none() {
                let anchor_index = rounded_anchor_index(raw_anchor_x, raw_anchor_y, width, height);
                rejections.push(topology_junction_rejection_from_branches(
                    TopologyJunctionRejectionReason::InvalidBranchGeometry,
                    anchor_index,
                    anchor_index,
                    width,
                    branch_topology_support(&sustained_branches),
                    contact_confidence[anchor_index],
                    topology_boundary_distance(
                        contact_confidence,
                        width,
                        height,
                        anchor_index % width,
                        anchor_index / width,
                        10,
                    ),
                    &raw_branches,
                    &sustained_branches,
                ));
                continue;
            };
            let signature = signature.expect("checked above");
            let directions = signature
                .iter()
                .map(|index| sustained_branches[*index].direction)
                .collect::<Vec<_>>();
            let topology_support = branch_topology_support(&sustained_branches);
            if topology_support < MIN_TOPOLOGY_SUPPORT {
                let anchor_index = rounded_anchor_index(raw_anchor_x, raw_anchor_y, width, height);
                rejections.push(topology_junction_rejection_from_branches(
                    TopologyJunctionRejectionReason::LowConfidence,
                    anchor_index,
                    anchor_index,
                    width,
                    topology_support,
                    contact_confidence[anchor_index],
                    topology_boundary_distance(
                        contact_confidence,
                        width,
                        height,
                        anchor_index % width,
                        anchor_index / width,
                        10,
                    ),
                    &raw_branches,
                    &sustained_branches,
                ));
                continue;
            }
            let (anchor_x, anchor_y) = bifurcation_anchor_from_child_courses(
                &sustained_graph_branches,
                signature,
                raw_anchor_x,
                raw_anchor_y,
                width,
            );
            let anchor_index = rounded_anchor_index(anchor_x, anchor_y, width, height);
            let anchor_px = anchor_index % width;
            let anchor_py = anchor_index / width;
            let boundary_distance = topology_boundary_distance(
                contact_confidence,
                width,
                height,
                anchor_px,
                anchor_py,
                10,
            );
            let contact_support = topology_contact_support(
                contact_confidence,
                width,
                height,
                anchor_px,
                anchor_py,
                4,
            );
            if boundary_distance < MIN_BOUNDARY_DISTANCE
                || contact_confidence[anchor_index] < MIN_FOREGROUND_CONFIDENCE
                || contact_support < MIN_CONTACT_SUPPORT
            {
                rejections.push(topology_junction_rejection_from_branches(
                    TopologyJunctionRejectionReason::NearBoundary,
                    anchor_index,
                    anchor_index,
                    width,
                    topology_support,
                    contact_confidence[anchor_index],
                    boundary_distance,
                    &raw_branches,
                    &sustained_branches,
                ));
                continue;
            }
            events.push(RidgeTopologyEvent {
                kind: RidgeTopologyKind::Bifurcation,
                x: anchor_x,
                y: anchor_y,
                other_x: None,
                other_y: None,
                confidence: topology_support,
                boundary_distance,
                directions,
                gap_length: None,
            });
        }
    }
    (
        suppress_nearby_bifurcation_events(events, 3.0),
        suppress_nearby_topology_rejections(rejections, 3.0),
    )
}

fn ridge_courses_from_skeleton(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
) -> Vec<RidgeCourse> {
    let mut courses = Vec::new();
    let mut visited_edges: HashSet<(usize, usize)> = HashSet::new();
    for start in 0..skeleton.len() {
        if !skeleton[start] || degrees[start] == 2 {
            continue;
        }
        let x = start % width;
        let y = start / width;
        for neighbor in neighbor_indexes(width, height, x, y)
            .into_iter()
            .filter(|neighbor| skeleton[*neighbor])
        {
            let edge = directed_edge(start, neighbor);
            if visited_edges.contains(&edge) {
                continue;
            }
            if let Some(course) = trace_ridge_course(
                skeleton,
                degrees,
                width,
                height,
                start,
                neighbor,
                &mut visited_edges,
            ) {
                courses.push(course);
            }
        }
    }
    courses
}

fn trace_ridge_course(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
    start: usize,
    first: usize,
    visited_edges: &mut HashSet<(usize, usize)>,
) -> Option<RidgeCourse> {
    let mut pixels = vec![start, first];
    let mut length = pixel_step_length(start, first, width);
    visited_edges.insert(directed_edge(start, first));
    let mut previous = start;
    let mut current = first;
    let mut guard = 0;
    while degrees[current] == 2 && guard < skeleton.len() {
        guard += 1;
        let next_candidates = neighbor_indexes(width, height, current % width, current / width)
            .into_iter()
            .filter(|neighbor| skeleton[*neighbor] && *neighbor != previous)
            .collect::<Vec<_>>();
        let Some(next) = next_candidates.into_iter().max_by(|left, right| {
            let continuation = |candidate: usize| {
                let incoming_x = (current % width) as f64 - (previous % width) as f64;
                let incoming_y = (current / width) as f64 - (previous / width) as f64;
                let outgoing_x = (candidate % width) as f64 - (current % width) as f64;
                let outgoing_y = (candidate / width) as f64 - (current / width) as f64;
                (incoming_x * outgoing_x + incoming_y * outgoing_y)
                    / (incoming_x.hypot(incoming_y) * outgoing_x.hypot(outgoing_y))
            };
            continuation(*left).total_cmp(&continuation(*right))
        }) else {
            break;
        };
        if visited_edges.contains(&directed_edge(current, next)) {
            break;
        }
        visited_edges.insert(directed_edge(current, next));
        length += pixel_step_length(current, next, width);
        previous = current;
        current = next;
        pixels.push(current);
    }
    (pixels.len() >= 2).then_some(RidgeCourse {
        start,
        end: current,
        pixels,
        length,
    })
}

fn directed_edge(first: usize, second: usize) -> (usize, usize) {
    if first < second {
        (first, second)
    } else {
        (second, first)
    }
}

fn course_endpoints(courses: &[RidgeCourse], degrees: &[usize]) -> Vec<CourseEndpoint> {
    let mut endpoints = Vec::with_capacity(courses.len() * 2);
    for (course_index, course) in courses.iter().enumerate() {
        endpoints.push(CourseEndpoint {
            course_index,
            at_start: true,
            index: course.start,
            degree: degrees[course.start],
        });
        endpoints.push(CourseEndpoint {
            course_index,
            at_start: false,
            index: course.end,
            degree: degrees[course.end],
        });
    }
    endpoints
}

fn cluster_course_endpoints(
    endpoints: &[CourseEndpoint],
    width: usize,
    radius: f64,
) -> Vec<Vec<usize>> {
    let mut visited = vec![false; endpoints.len()];
    let mut clusters = Vec::new();
    for seed in 0..endpoints.len() {
        if visited[seed] {
            continue;
        }
        let mut cluster = Vec::new();
        let mut queue = VecDeque::from([seed]);
        visited[seed] = true;
        while let Some(endpoint_index) = queue.pop_front() {
            cluster.push(endpoint_index);
            let endpoint = &endpoints[endpoint_index];
            let x = (endpoint.index % width) as f64;
            let y = (endpoint.index / width) as f64;
            for candidate_index in 0..endpoints.len() {
                if visited[candidate_index] {
                    continue;
                }
                let candidate = &endpoints[candidate_index];
                let dx = (candidate.index % width) as f64 - x;
                let dy = (candidate.index / width) as f64 - y;
                if dx.hypot(dy) <= radius {
                    visited[candidate_index] = true;
                    queue.push_back(candidate_index);
                }
            }
        }
        clusters.push(cluster);
    }
    clusters
}

fn course_endpoint_cluster_geometry(
    courses: &[RidgeCourse],
    endpoints: &[CourseEndpoint],
    cluster: &[usize],
    width: usize,
    height: usize,
) -> Option<(f64, f64, Vec<GraphCourseBranch>)> {
    let raw_anchor_x = cluster
        .iter()
        .map(|endpoint_index| (endpoints[*endpoint_index].index % width) as f64)
        .sum::<f64>()
        / cluster.len() as f64;
    let raw_anchor_y = cluster
        .iter()
        .map(|endpoint_index| (endpoints[*endpoint_index].index / width) as f64)
        .sum::<f64>()
        / cluster.len() as f64;
    let mut branches = Vec::new();
    let mut lines = Vec::new();
    let mut used_course_sides = HashSet::new();
    let cluster_set = cluster.iter().copied().collect::<HashSet<_>>();
    for endpoint_index in cluster {
        let endpoint = &endpoints[*endpoint_index];
        if !used_course_sides.insert((endpoint.course_index, endpoint.at_start)) {
            continue;
        }
        if cluster_set.contains(&opposite_course_endpoint_index(*endpoint_index)) {
            continue;
        }
        let course = &courses[endpoint.course_index];
        let samples = course_samples_from_endpoint(course, endpoint.at_start);
        let Some((direction, _fit_residual)) =
            fit_branch_course_direction(raw_anchor_x, raw_anchor_y, &samples, width)
        else {
            continue;
        };
        let line_sample = samples
            .get(samples.len().min(6).saturating_sub(1))
            .copied()
            .unwrap_or(endpoint.index);
        lines.push((
            (line_sample % width) as f64,
            (line_sample / width) as f64,
            direction,
        ));
        let current_x = if endpoint.at_start {
            course.end % width
        } else {
            course.start % width
        };
        let current_y = if endpoint.at_start {
            course.end / width
        } else {
            course.start / width
        };
        branches.push(GraphCourseBranch {
            branch: SkeletonBranch {
                direction,
                length: course.length,
                reaches_edge: current_x <= 1
                    || current_y <= 1
                    || current_x + 2 >= width
                    || current_y + 2 >= height,
            },
            samples,
        });
    }
    if branches.len() < 3 {
        return None;
    }
    let (anchor_x, anchor_y) =
        estimate_course_intersection_anchor(&lines, raw_anchor_x, raw_anchor_y)
            .unwrap_or((raw_anchor_x, raw_anchor_y));
    Some((anchor_x, anchor_y, branches))
}

fn deduplicate_graph_branch_directions(branches: &mut Vec<GraphCourseBranch>, tolerance: f64) {
    let mut unique: Vec<GraphCourseBranch> = Vec::new();
    for branch in branches.drain(..) {
        if let Some(existing) = unique.iter_mut().find(|existing| {
            directional_angle_error(existing.branch.direction, branch.branch.direction) <= tolerance
        }) {
            if branch.branch.length > existing.branch.length {
                *existing = branch;
            }
        } else {
            unique.push(branch);
        }
    }
    *branches = unique;
}

fn topology_bifurcation_signature_indexed(branches: &[SkeletonBranch]) -> Option<[usize; 3]> {
    if branches.len() < 3 {
        return None;
    }
    const MIN_DIVERGING_DEFLECTION: f64 = 8.0_f64.to_radians();
    const MAX_CHILD_DEFLECTION: f64 = 110.0_f64.to_radians();
    const MIN_SPLIT_ANGLE: f64 = 12.0_f64.to_radians();
    const MAX_SPLIT_ANGLE: f64 = 140.0_f64.to_radians();
    let mut best = None;
    let mut best_score = f64::INFINITY;
    for trunk in 0..branches.len() {
        for first_child in 0..branches.len() {
            if first_child == trunk {
                continue;
            }
            for second_child in first_child + 1..branches.len() {
                if second_child == trunk {
                    continue;
                }
                let opposite = wrap_angle(branches[trunk].direction + PI);
                let first_deflection =
                    directional_angle_error(opposite, branches[first_child].direction);
                let second_deflection =
                    directional_angle_error(opposite, branches[second_child].direction);
                let split = directional_angle_error(
                    branches[first_child].direction,
                    branches[second_child].direction,
                );
                if first_deflection.max(second_deflection) < MIN_DIVERGING_DEFLECTION
                    || first_deflection > MAX_CHILD_DEFLECTION
                    || second_deflection > MAX_CHILD_DEFLECTION
                    || !(MIN_SPLIT_ANGLE..=MAX_SPLIT_ANGLE).contains(&split)
                {
                    continue;
                }
                let score = first_deflection.min(second_deflection)
                    + 0.25 * first_deflection.max(second_deflection);
                if score < best_score {
                    best_score = score;
                    best = Some([trunk, first_child, second_child]);
                }
            }
        }
    }
    best
}

fn bifurcation_anchor_from_child_courses(
    branches: &[GraphCourseBranch],
    signature: [usize; 3],
    fallback_x: f64,
    fallback_y: f64,
    width: usize,
) -> (f64, f64) {
    let first_child = &branches[signature[1]];
    let second_child = &branches[signature[2]];
    let Some((x, y, distance)) = closest_child_course_midpoint(
        &first_child.samples,
        &second_child.samples,
        fallback_x,
        fallback_y,
        width,
    ) else {
        return (fallback_x, fallback_y);
    };
    let displacement = (x - fallback_x).hypot(y - fallback_y);
    if distance <= 5.0 && displacement <= 20.0 {
        (x, y)
    } else {
        (fallback_x, fallback_y)
    }
}

fn closest_child_course_midpoint(
    first_samples: &[usize],
    second_samples: &[usize],
    fallback_x: f64,
    fallback_y: f64,
    width: usize,
) -> Option<(f64, f64, f64)> {
    let mut best = None;
    let mut best_score = f64::INFINITY;
    for first in first_samples.iter().take(24) {
        let first_x = (*first % width) as f64;
        let first_y = (*first / width) as f64;
        for second in second_samples.iter().take(24) {
            let second_x = (*second % width) as f64;
            let second_y = (*second / width) as f64;
            let separation = (first_x - second_x).hypot(first_y - second_y);
            let midpoint_x = (first_x + second_x) * 0.5;
            let midpoint_y = (first_y + second_y) * 0.5;
            let displacement = (midpoint_x - fallback_x).hypot(midpoint_y - fallback_y);
            if displacement > 20.0 {
                continue;
            }
            // Prefer the point where the two selected child courses are
            // closest, while mildly preferring a real downstream move over an
            // immediate local junction-pixel contact.
            let score = separation - 0.05 * displacement;
            if score < best_score {
                best_score = score;
                best = Some((midpoint_x, midpoint_y, separation));
            }
        }
    }
    best
}

fn expand_course_endpoint_cluster(
    courses: &[RidgeCourse],
    endpoints: &[CourseEndpoint],
    seed_cluster: &[usize],
    width: usize,
    spatial_radius: f64,
    absorb_length: f64,
) -> Vec<usize> {
    let mut in_cluster = vec![false; endpoints.len()];
    let mut queue = VecDeque::new();
    for endpoint_index in seed_cluster {
        if !in_cluster[*endpoint_index] {
            in_cluster[*endpoint_index] = true;
            queue.push_back(*endpoint_index);
        }
    }
    while let Some(endpoint_index) = queue.pop_front() {
        let endpoint = &endpoints[endpoint_index];
        let endpoint_x = (endpoint.index % width) as f64;
        let endpoint_y = (endpoint.index / width) as f64;
        let opposite = opposite_course_endpoint_index(endpoint_index);
        if courses[endpoint.course_index].length <= absorb_length && !in_cluster[opposite] {
            in_cluster[opposite] = true;
            queue.push_back(opposite);
        }
        for candidate_index in 0..endpoints.len() {
            if in_cluster[candidate_index] {
                continue;
            }
            let candidate = &endpoints[candidate_index];
            let dx = (candidate.index % width) as f64 - endpoint_x;
            let dy = (candidate.index / width) as f64 - endpoint_y;
            if dx.hypot(dy) <= spatial_radius {
                in_cluster[candidate_index] = true;
                queue.push_back(candidate_index);
            }
        }
    }
    in_cluster
        .iter()
        .enumerate()
        .filter_map(|(index, in_cluster)| (*in_cluster).then_some(index))
        .collect()
}

fn opposite_course_endpoint_index(endpoint_index: usize) -> usize {
    if endpoint_index % 2 == 0 {
        endpoint_index + 1
    } else {
        endpoint_index - 1
    }
}

fn course_samples_from_endpoint(course: &RidgeCourse, at_start: bool) -> Vec<usize> {
    if at_start {
        course.pixels.iter().skip(1).copied().collect()
    } else {
        course.pixels.iter().rev().skip(1).copied().collect()
    }
}

fn estimate_course_intersection_anchor(
    lines: &[(f64, f64, f64)],
    fallback_x: f64,
    fallback_y: f64,
) -> Option<(f64, f64)> {
    let mut intersections = Vec::new();
    for first in 0..lines.len() {
        for second in first + 1..lines.len() {
            let Some((x, y)) = line_intersection(lines[first], lines[second]) else {
                continue;
            };
            if (x - fallback_x).hypot(y - fallback_y) <= 8.0 {
                intersections.push((x, y));
            }
        }
    }
    if intersections.is_empty() {
        return None;
    }
    let x = intersections
        .iter()
        .map(|intersection| intersection.0)
        .sum::<f64>()
        / intersections.len() as f64;
    let y = intersections
        .iter()
        .map(|intersection| intersection.1)
        .sum::<f64>()
        / intersections.len() as f64;
    Some((x, y))
}

fn line_intersection(first: (f64, f64, f64), second: (f64, f64, f64)) -> Option<(f64, f64)> {
    let (first_x, first_y, first_direction) = first;
    let (second_x, second_y, second_direction) = second;
    let first_dx = first_direction.cos();
    let first_dy = first_direction.sin();
    let second_dx = second_direction.cos();
    let second_dy = second_direction.sin();
    let determinant = first_dx * second_dy - first_dy * second_dx;
    if determinant.abs() < 1.0e-6 {
        return None;
    }
    let delta_x = second_x - first_x;
    let delta_y = second_y - first_y;
    let t = (delta_x * second_dy - delta_y * second_dx) / determinant;
    Some((first_x + t * first_dx, first_y + t * first_dy))
}

fn rounded_anchor_index(anchor_x: f64, anchor_y: f64, width: usize, height: usize) -> usize {
    let x = anchor_x.round().clamp(0.0, (width - 1) as f64) as usize;
    let y = anchor_y.round().clamp(0.0, (height - 1) as f64) as usize;
    y * width + x
}

fn suppress_nearby_bifurcation_events(
    mut events: Vec<RidgeTopologyEvent>,
    radius: f64,
) -> Vec<RidgeTopologyEvent> {
    events.sort_by(|left, right| {
        right
            .confidence
            .total_cmp(&left.confidence)
            .then_with(|| right.boundary_distance.total_cmp(&left.boundary_distance))
    });
    let mut retained: Vec<RidgeTopologyEvent> = Vec::new();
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

fn branch_topology_support(sustained_branches: &[SkeletonBranch]) -> f64 {
    const DIRECTION_FIT_LENGTH: f64 = 10.0;
    let mut lengths = sustained_branches
        .iter()
        .map(|branch| branch.length.min(DIRECTION_FIT_LENGTH) / DIRECTION_FIT_LENGTH)
        .collect::<Vec<_>>();
    lengths.sort_by(|left, right| right.total_cmp(left));
    lengths.iter().take(3).sum::<f64>() / 3.0
}

fn topology_junction_rejection_from_branches(
    reason: TopologyJunctionRejectionReason,
    seed: usize,
    anchor: usize,
    width: usize,
    confidence: f64,
    foreground_confidence: f64,
    boundary_distance: f64,
    branches: &[SkeletonBranch],
    sustained_branches: &[SkeletonBranch],
) -> TopologyJunctionRejection {
    TopologyJunctionRejection {
        reason,
        seed_x: (seed % width) as f64,
        seed_y: (seed / width) as f64,
        x: (anchor % width) as f64,
        y: (anchor / width) as f64,
        confidence,
        foreground_confidence,
        boundary_distance,
        raw_branch_count: branches.len(),
        sustained_branch_count: sustained_branches.len(),
        raw_branch_lengths: branches.iter().map(|branch| branch.length).collect(),
        sustained_branch_lengths: sustained_branches
            .iter()
            .map(|branch| branch.length)
            .collect(),
        raw_branch_directions: branches.iter().map(|branch| branch.direction).collect(),
        sustained_branch_directions: sustained_branches
            .iter()
            .map(|branch| branch.direction)
            .collect(),
    }
}

fn suppress_nearby_topology_rejections(
    mut rejections: Vec<TopologyJunctionRejection>,
    radius: f64,
) -> Vec<TopologyJunctionRejection> {
    rejections.sort_by(|left, right| {
        right
            .sustained_branch_count
            .cmp(&left.sustained_branch_count)
            .then_with(|| right.raw_branch_count.cmp(&left.raw_branch_count))
            .then_with(|| right.confidence.total_cmp(&left.confidence))
            .then_with(|| {
                rejection_branch_length_sum(right).total_cmp(&rejection_branch_length_sum(left))
            })
    });
    let mut retained: Vec<TopologyJunctionRejection> = Vec::new();
    for rejection in rejections {
        if retained.iter().any(|other| {
            (other.seed_x - rejection.seed_x).hypot(other.seed_y - rejection.seed_y) <= radius
        }) {
            continue;
        }
        retained.push(rejection);
    }
    retained.sort_by(|left, right| {
        left.seed_y
            .total_cmp(&right.seed_y)
            .then_with(|| left.seed_x.total_cmp(&right.seed_x))
    });
    retained
}

fn rejection_branch_length_sum(rejection: &TopologyJunctionRejection) -> f64 {
    rejection.sustained_branch_lengths.iter().sum()
}

pub(in crate::features) fn topology_bifurcation_signature(
    branches: &[SkeletonBranch],
) -> Option<Vec<f64>> {
    if branches.len() < 3 {
        return None;
    }
    // A fingerprint bifurcation is commonly asymmetric: one child continues
    // the trunk while the other peels away. Requiring both children to turn
    // substantially rejects precisely that common shape.
    const MIN_DIVERGING_DEFLECTION: f64 = 8.0_f64.to_radians();
    const MAX_CHILD_DEFLECTION: f64 = 110.0_f64.to_radians();
    const MIN_SPLIT_ANGLE: f64 = 12.0_f64.to_radians();
    const MAX_SPLIT_ANGLE: f64 = 140.0_f64.to_radians();
    let mut best = None;
    let mut best_score = f64::INFINITY;
    for trunk in 0..branches.len() {
        for first_child in 0..branches.len() {
            if first_child == trunk {
                continue;
            }
            for second_child in first_child + 1..branches.len() {
                if second_child == trunk {
                    continue;
                }
                let opposite = wrap_angle(branches[trunk].direction + PI);
                let first_deflection =
                    directional_angle_error(opposite, branches[first_child].direction);
                let second_deflection =
                    directional_angle_error(opposite, branches[second_child].direction);
                let split = directional_angle_error(
                    branches[first_child].direction,
                    branches[second_child].direction,
                );
                if first_deflection.max(second_deflection) < MIN_DIVERGING_DEFLECTION
                    || first_deflection > MAX_CHILD_DEFLECTION
                    || second_deflection > MAX_CHILD_DEFLECTION
                    || !(MIN_SPLIT_ANGLE..=MAX_SPLIT_ANGLE).contains(&split)
                {
                    continue;
                }
                // Prefer a clear trunk continuation plus a sustained diverging
                // child, without requiring the split to be symmetric.
                let score = first_deflection.min(second_deflection)
                    + 0.25 * first_deflection.max(second_deflection);
                if score < best_score {
                    best_score = score;
                    best = Some(vec![
                        branches[trunk].direction,
                        branches[first_child].direction,
                        branches[second_child].direction,
                    ]);
                }
            }
        }
    }
    best
}

pub(in crate::features) fn deduplicate_branch_directions(
    branches: &mut Vec<SkeletonBranch>,
    tolerance: f64,
) {
    let mut unique: Vec<SkeletonBranch> = Vec::new();
    for branch in branches.drain(..) {
        if let Some(existing) = unique.iter_mut().find(|existing| {
            directional_angle_error(existing.direction, branch.direction) <= tolerance
        }) {
            if branch.length > existing.length {
                *existing = branch;
            }
        } else {
            unique.push(branch);
        }
    }
    *branches = unique;
}

fn converging_skeleton_branches(
    skeleton: &[bool],
    width: usize,
    height: usize,
    anchor: usize,
    search_radius: f64,
) -> Vec<SkeletonBranch> {
    let anchor_x = (anchor % width) as f64;
    let anchor_y = (anchor / width) as f64;
    let radius = search_radius.ceil() as usize;
    let min_x = (anchor % width).saturating_sub(radius);
    let max_x = (anchor % width + radius).min(width - 1);
    let min_y = (anchor / width).saturating_sub(radius);
    let max_y = (anchor / width + radius).min(height - 1);
    let mut starts = Vec::new();
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let index = y * width + x;
            if !skeleton[index] {
                continue;
            }
            let distance = (x as f64 - anchor_x).hypot(y as f64 - anchor_y);
            if distance > search_radius || distance <= 0.5 {
                continue;
            }
            starts.push((distance, index));
        }
    }
    starts.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut branches = Vec::new();
    for (_, start) in starts {
        if branches.iter().any(|branch: &SkeletonBranch| {
            let start_direction =
                ((start / width) as f64 - anchor_y).atan2((start % width) as f64 - anchor_x);
            directional_angle_error(branch.direction, start_direction) <= 10.0_f64.to_radians()
        }) {
            continue;
        }
        if let Some(branch) =
            trace_converging_branch_from_anchor(skeleton, width, height, anchor, start)
        {
            branches.push(branch);
        }
    }
    branches.sort_by(|left, right| right.length.total_cmp(&left.length));
    branches
}

fn trace_converging_branch_from_anchor(
    skeleton: &[bool],
    width: usize,
    height: usize,
    anchor: usize,
    start: usize,
) -> Option<SkeletonBranch> {
    let anchor_x = (anchor % width) as f64;
    let anchor_y = (anchor / width) as f64;
    let mut current = start;
    let mut length = ((start % width) as f64 - anchor_x).hypot((start / width) as f64 - anchor_y);
    let mut samples = vec![start];
    let mut previous_direction = (
        (start % width) as f64 - anchor_x,
        (start / width) as f64 - anchor_y,
    );
    let mut guard = 0;
    while guard < 64 {
        guard += 1;
        let x = current % width;
        let y = current / width;
        let next_candidates = neighbor_indexes(width, height, x, y)
            .into_iter()
            .filter(|neighbor| skeleton[*neighbor] && !samples.contains(neighbor))
            .collect::<Vec<_>>();
        if next_candidates.is_empty() {
            break;
        }
        let next = next_candidates.into_iter().max_by(|left, right| {
            let continuation = |candidate: usize| {
                let dx = (candidate % width) as f64 - (current % width) as f64;
                let dy = (candidate / width) as f64 - (current / width) as f64;
                (previous_direction.0 * dx + previous_direction.1 * dy)
                    / (previous_direction.0.hypot(previous_direction.1) * dx.hypot(dy))
            };
            continuation(*left).total_cmp(&continuation(*right))
        })?;
        let dx = (next % width) as f64 - (current % width) as f64;
        let dy = (next / width) as f64 - (current / width) as f64;
        let continuation = (previous_direction.0 * dx + previous_direction.1 * dy)
            / (previous_direction.0.hypot(previous_direction.1) * dx.hypot(dy));
        if continuation < 65.0_f64.to_radians().cos() {
            break;
        }
        length += pixel_step_length(current, next, width);
        current = next;
        previous_direction = (dx, dy);
        samples.push(current);
    }
    let (direction, _fit_residual) =
        fit_branch_course_direction(anchor_x, anchor_y, &samples, width)?;
    let current_x = current % width;
    let current_y = current / width;
    let reaches_edge =
        current_x <= 1 || current_y <= 1 || current_x + 2 >= width || current_y + 2 >= height;
    Some(SkeletonBranch {
        direction,
        length,
        reaches_edge,
    })
}

fn fit_branch_course_direction(
    anchor_x: f64,
    anchor_y: f64,
    samples: &[usize],
    width: usize,
) -> Option<(f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    let fit_start = samples.len().min(2);
    let fit_end = samples.len().min(12);
    let fit_samples = if fit_end > fit_start + 2 {
        &samples[fit_start..fit_end]
    } else {
        samples
    };
    let mean_x = fit_samples
        .iter()
        .map(|index| (*index % width) as f64)
        .sum::<f64>()
        / fit_samples.len() as f64;
    let mean_y = fit_samples
        .iter()
        .map(|index| (*index / width) as f64)
        .sum::<f64>()
        / fit_samples.len() as f64;
    let direction = if (mean_x - anchor_x).hypot(mean_y - anchor_y) > 1.0e-6 {
        (mean_y - anchor_y).atan2(mean_x - anchor_x)
    } else {
        let sample = *fit_samples.last()?;
        ((sample / width) as f64 - anchor_y).atan2((sample % width) as f64 - anchor_x)
    };
    let normal_x = -direction.sin();
    let normal_y = direction.cos();
    let residual = (fit_samples
        .iter()
        .map(|sample| {
            let dx = (*sample % width) as f64 - anchor_x;
            let dy = (*sample / width) as f64 - anchor_y;
            let distance = dx * normal_x + dy * normal_y;
            distance * distance
        })
        .sum::<f64>()
        / fit_samples.len() as f64)
        .sqrt();
    Some((direction, residual))
}
