use std::collections::{HashMap, HashSet};

use crate::{
    RidgeBoundarySide, RidgeCourseEvidence, RidgeCourseKind, RidgeMap, RidgeNodeId, RidgeNodeKind,
    RidgePoint, RidgeTopologyRole,
};

pub(super) fn ridge_map_from_skeleton(
    skeleton: &[bool],
    topology_binary: &[bool],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
) -> RidgeMap {
    debug_assert_eq!(skeleton.len(), width * height);
    debug_assert_eq!(topology_binary.len(), width * height);
    debug_assert_eq!(contact_confidence.len(), width * height);

    let adjacency = build_effective_adjacency(skeleton, width, height);
    let degrees = effective_degrees(&adjacency);
    let mut map = RidgeMap::new();
    let mut nodes_by_pixel = HashMap::new();
    for index in 0..skeleton.len() {
        if !should_seed_graph_node(skeleton, &degrees, index, width, height) {
            continue;
        }
        let node_id = add_node_for_pixel(
            &mut map,
            &mut nodes_by_pixel,
            index,
            degrees[index],
            contact_confidence[index],
            width,
            height,
        );
        debug_assert_eq!(nodes_by_pixel.get(&index).copied(), Some(node_id));
    }

    let mut visited_edges = HashSet::new();
    for start in 0..skeleton.len() {
        if !should_seed_graph_node(skeleton, &degrees, start, width, height) {
            continue;
        }
        let start_node = *nodes_by_pixel.entry(start).or_insert_with(|| {
            add_node_for_pixel(
                &mut map,
                &mut HashMap::new(),
                start,
                degrees[start],
                contact_confidence[start],
                width,
                height,
            )
        });
        for &neighbor in &adjacency[start] {
            let edge = ordered_edge(start, neighbor);
            if visited_edges.contains(&edge) {
                continue;
            }
            let Some(course) = trace_course(
                &adjacency,
                &degrees,
                width,
                height,
                start,
                neighbor,
                &mut visited_edges,
            ) else {
                continue;
            };
            let end = *course.pixels.last().unwrap_or(&start);
            let end_node = *nodes_by_pixel.entry(end).or_insert_with(|| {
                add_node_for_pixel(
                    &mut map,
                    &mut HashMap::new(),
                    end,
                    degrees[end],
                    contact_confidence[end],
                    width,
                    height,
                )
            });
            add_course_to_map(
                &mut map,
                contact_confidence,
                width,
                start_node,
                end_node,
                &course.pixels,
            );
        }
    }

    add_cycle_courses(
        &mut map,
        skeleton,
        contact_confidence,
        &adjacency,
        &degrees,
        &mut visited_edges,
        width,
        height,
    );

    reclassify_near_boundary_supported_endpoints(&mut map, topology_binary, width, height);
    map
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ridge_map_from_scaled_skeleton(
    high_res_skeleton: &[bool],
    topology_binary: &[bool],
    contact_confidence: &[f64],
    source_width: usize,
    source_height: usize,
    high_res_width: usize,
    high_res_height: usize,
    scale: usize,
) -> RidgeMap {
    if scale <= 1 {
        return ridge_map_from_skeleton(
            high_res_skeleton,
            topology_binary,
            contact_confidence,
            source_width,
            source_height,
        );
    }
    debug_assert_eq!(high_res_skeleton.len(), high_res_width * high_res_height);
    debug_assert_eq!(topology_binary.len(), source_width * source_height);
    debug_assert_eq!(contact_confidence.len(), source_width * source_height);

    let adjacency = build_effective_adjacency(high_res_skeleton, high_res_width, high_res_height);
    let degrees = effective_degrees(&adjacency);
    let mut map = RidgeMap::new();
    let mut nodes_by_pixel = HashMap::new();
    for index in 0..high_res_skeleton.len() {
        if !should_seed_graph_node(
            high_res_skeleton,
            &degrees,
            index,
            high_res_width,
            high_res_height,
        ) {
            continue;
        }
        let node_id = add_scaled_node_for_pixel(
            &mut map,
            &mut nodes_by_pixel,
            index,
            degrees[index],
            contact_confidence,
            source_width,
            source_height,
            high_res_width,
            high_res_height,
            scale,
        );
        debug_assert_eq!(nodes_by_pixel.get(&index).copied(), Some(node_id));
    }

    let mut visited_edges = HashSet::new();
    for start in 0..high_res_skeleton.len() {
        if !should_seed_graph_node(
            high_res_skeleton,
            &degrees,
            start,
            high_res_width,
            high_res_height,
        ) {
            continue;
        }
        let start_node = *nodes_by_pixel.entry(start).or_insert_with(|| {
            add_scaled_node_for_pixel(
                &mut map,
                &mut HashMap::new(),
                start,
                degrees[start],
                contact_confidence,
                source_width,
                source_height,
                high_res_width,
                high_res_height,
                scale,
            )
        });
        for &neighbor in &adjacency[start] {
            let edge = ordered_edge(start, neighbor);
            if visited_edges.contains(&edge) {
                continue;
            }
            let Some(course) = trace_course(
                &adjacency,
                &degrees,
                high_res_width,
                high_res_height,
                start,
                neighbor,
                &mut visited_edges,
            ) else {
                continue;
            };
            let end = *course.pixels.last().unwrap_or(&start);
            let end_node = *nodes_by_pixel.entry(end).or_insert_with(|| {
                add_scaled_node_for_pixel(
                    &mut map,
                    &mut HashMap::new(),
                    end,
                    degrees[end],
                    contact_confidence,
                    source_width,
                    source_height,
                    high_res_width,
                    high_res_height,
                    scale,
                )
            });
            add_scaled_course_to_map(
                &mut map,
                contact_confidence,
                source_width,
                source_height,
                high_res_width,
                scale,
                start_node,
                end_node,
                &course.pixels,
            );
        }
    }

    add_scaled_cycle_courses(
        &mut map,
        high_res_skeleton,
        contact_confidence,
        &adjacency,
        &degrees,
        &mut visited_edges,
        source_width,
        source_height,
        high_res_width,
        high_res_height,
        scale,
    );

    reclassify_near_boundary_supported_endpoints(
        &mut map,
        topology_binary,
        source_width,
        source_height,
    );
    map
}

const BOUNDARY_EXIT_ENDPOINT_MAX_DISTANCE_PX: f64 = 7.0;
const BOUNDARY_EXIT_TANGENT_TRACE_DISTANCE_PX: f64 = 10.0;
const BOUNDARY_EXIT_MIN_BINARY_SUPPORT: f64 = 0.60;

const EFFECTIVE_NEIGHBOR_OFFSETS: [(isize, isize); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

fn build_effective_adjacency(skeleton: &[bool], width: usize, height: usize) -> Vec<Vec<usize>> {
    let mut adjacency = vec![Vec::new(); skeleton.len()];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if !skeleton[index] {
                continue;
            }
            for (dx, dy) in EFFECTIVE_NEIGHBOR_OFFSETS {
                let Some(neighbor) =
                    effective_neighbor_index(skeleton, width, height, x, y, dx, dy)
                else {
                    continue;
                };
                if neighbor <= index {
                    continue;
                }
                adjacency[index].push(neighbor);
                adjacency[neighbor].push(index);
            }
        }
    }
    adjacency
}

pub(super) fn effective_adjacency_edges_from_skeleton(
    skeleton: &[bool],
    width: usize,
    height: usize,
) -> Vec<(usize, usize)> {
    let adjacency = build_effective_adjacency(skeleton, width, height);
    let mut edges = Vec::new();
    for (from, neighbors) in adjacency.iter().enumerate() {
        for &to in neighbors {
            if from < to {
                edges.push((from, to));
            }
        }
    }
    edges
}

fn effective_neighbor_index(
    skeleton: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: isize,
    dy: isize,
) -> Option<usize> {
    let nx = x.checked_add_signed(dx)?;
    let ny = y.checked_add_signed(dy)?;
    if nx >= width || ny >= height {
        return None;
    }
    let neighbor = ny * width + nx;
    if !skeleton[neighbor] || !should_keep_effective_edge(skeleton, width, height, x, y, dx, dy) {
        return None;
    }
    Some(neighbor)
}

fn should_keep_effective_edge(
    skeleton: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: isize,
    dy: isize,
) -> bool {
    if dx == 0 || dy == 0 {
        return true;
    }
    // Suppress a diagonal shortcut when either orthogonal corner pixel exists.
    //
    // This mirrors the C# prototype's effective-adjacency rule: a diagonal
    // edge is only effective when the two pixels touch purely diagonally. If
    // one orthogonal corner exists, keeping both the orthogonal edge and the
    // diagonal edge fabricates an extra graph degree at an ordinary stair-step.
    !skeleton_pixel(skeleton, width, height, x.checked_add_signed(dx), Some(y))
        && !skeleton_pixel(skeleton, width, height, Some(x), y.checked_add_signed(dy))
}

fn skeleton_pixel(
    skeleton: &[bool],
    width: usize,
    height: usize,
    x: Option<usize>,
    y: Option<usize>,
) -> bool {
    let (Some(x), Some(y)) = (x, y) else {
        return false;
    };
    x < width && y < height && skeleton[y * width + x]
}

fn effective_degrees(adjacency: &[Vec<usize>]) -> Vec<usize> {
    adjacency.iter().map(Vec::len).collect()
}

fn add_node_for_pixel(
    map: &mut RidgeMap,
    nodes_by_pixel: &mut HashMap<usize, RidgeNodeId>,
    index: usize,
    degree: usize,
    confidence: f64,
    width: usize,
    height: usize,
) -> RidgeNodeId {
    if let Some(id) = nodes_by_pixel.get(&index) {
        return *id;
    }
    let x = index % width;
    let y = index / width;
    let boundary_side = boundary_side(x, y, width, height);
    let kind = if boundary_side.is_some() {
        RidgeNodeKind::BoundaryExit
    } else if degree >= 3 {
        RidgeNodeKind::Junction
    } else {
        RidgeNodeKind::Endpoint
    };
    let id = map.add_node(
        kind,
        RidgePoint::new(x as f64, y as f64),
        confidence,
        boundary_side,
    );
    nodes_by_pixel.insert(index, id);
    id
}

#[allow(clippy::too_many_arguments)]
fn add_scaled_node_for_pixel(
    map: &mut RidgeMap,
    nodes_by_pixel: &mut HashMap<usize, RidgeNodeId>,
    index: usize,
    degree: usize,
    contact_confidence: &[f64],
    source_width: usize,
    source_height: usize,
    high_res_width: usize,
    high_res_height: usize,
    scale: usize,
) -> RidgeNodeId {
    if let Some(id) = nodes_by_pixel.get(&index) {
        return *id;
    }
    let high_x = index % high_res_width;
    let high_y = index / high_res_width;
    let point = scaled_point(high_x, high_y, source_width, source_height, scale);
    let boundary_side = boundary_side(high_x, high_y, high_res_width, high_res_height);
    let kind = if boundary_side.is_some() {
        RidgeNodeKind::BoundaryExit
    } else if degree >= 3 {
        RidgeNodeKind::Junction
    } else {
        RidgeNodeKind::Endpoint
    };
    let source_index =
        scaled_source_index(index, high_res_width, source_width, source_height, scale);
    let id = map.add_node(kind, point, contact_confidence[source_index], boundary_side);
    nodes_by_pixel.insert(index, id);
    id
}

fn reclassify_near_boundary_supported_endpoints(
    map: &mut RidgeMap,
    topology_binary: &[bool],
    width: usize,
    height: usize,
) {
    let node_ids = map.nodes.iter().map(|node| node.id).collect::<Vec<_>>();
    for node_id in node_ids {
        let Some(node) = map.node(node_id) else {
            continue;
        };
        if node.kind != RidgeNodeKind::Endpoint
            || node.boundary_side.is_some()
            || distance_to_boundary(node.position, width, height)
                > BOUNDARY_EXIT_ENDPOINT_MAX_DISTANCE_PX
        {
            continue;
        }
        let incident = map.incident_courses(node_id);
        if incident.len() != 1 {
            continue;
        }
        let Some(inward_tangent) =
            incident[0].tangent_from_node(node_id, BOUNDARY_EXIT_TANGENT_TRACE_DISTANCE_PX)
        else {
            continue;
        };
        let outward_direction = inward_tangent.direction + std::f64::consts::PI;
        let Some((side, distance)) =
            boundary_hit_along_ray(node.position, outward_direction, width, height)
        else {
            continue;
        };
        if distance > BOUNDARY_EXIT_ENDPOINT_MAX_DISTANCE_PX {
            continue;
        }
        if binary_support_along_ray(
            topology_binary,
            width,
            height,
            node.position,
            outward_direction,
            distance,
        ) < BOUNDARY_EXIT_MIN_BINARY_SUPPORT
        {
            continue;
        }
        if let Some(node) = map.nodes.get_mut(node_id.0 as usize) {
            node.kind = RidgeNodeKind::BoundaryExit;
            node.boundary_side = Some(side);
        }
    }
}

fn distance_to_boundary(point: RidgePoint, width: usize, height: usize) -> f64 {
    point
        .x
        .min(point.y)
        .min((width - 1) as f64 - point.x)
        .min((height - 1) as f64 - point.y)
}

fn boundary_hit_along_ray(
    point: RidgePoint,
    direction: f64,
    width: usize,
    height: usize,
) -> Option<(RidgeBoundarySide, f64)> {
    let dx = direction.cos();
    let dy = direction.sin();
    let mut candidates = Vec::with_capacity(4);
    if dx < -f64::EPSILON {
        candidates.push((RidgeBoundarySide::Left, -point.x / dx));
    }
    if dx > f64::EPSILON {
        candidates.push((
            RidgeBoundarySide::Right,
            ((width - 1) as f64 - point.x) / dx,
        ));
    }
    if dy < -f64::EPSILON {
        candidates.push((RidgeBoundarySide::Top, -point.y / dy));
    }
    if dy > f64::EPSILON {
        candidates.push((
            RidgeBoundarySide::Bottom,
            ((height - 1) as f64 - point.y) / dy,
        ));
    }
    candidates
        .into_iter()
        .filter(|(_, distance)| *distance >= -f64::EPSILON)
        .min_by(|left, right| left.1.total_cmp(&right.1))
}

fn binary_support_along_ray(
    topology_binary: &[bool],
    width: usize,
    height: usize,
    origin: RidgePoint,
    direction: f64,
    distance: f64,
) -> f64 {
    let steps = distance.ceil().max(1.0) as usize;
    let dx = direction.cos();
    let dy = direction.sin();
    let mut supported = 0;
    let mut total = 0;
    for step in 0..=steps {
        let t = distance * step as f64 / steps as f64;
        let x = (origin.x + dx * t).round();
        let y = (origin.y + dy * t).round();
        if x < 0.0 || y < 0.0 || x >= width as f64 || y >= height as f64 {
            continue;
        }
        total += 1;
        if topology_binary[y as usize * width + x as usize] {
            supported += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        supported as f64 / total as f64
    }
}

fn should_seed_graph_node(
    skeleton: &[bool],
    degrees: &[usize],
    index: usize,
    width: usize,
    height: usize,
) -> bool {
    if !skeleton[index] || degrees[index] == 2 {
        return false;
    }
    // Boundary contacts are inherently clipped. Treat the first boundary pixel
    // reached by an interior course as the boundary-exit node, but do not seed
    // graph walks from every high-degree pixel in a ridge that happens to run
    // along the frame edge.
    !is_boundary_index(index, width, height) || degrees[index] <= 1
}

struct PixelCourse {
    pixels: Vec<usize>,
}

fn trace_course(
    adjacency: &[Vec<usize>],
    degrees: &[usize],
    width: usize,
    height: usize,
    start: usize,
    first: usize,
    visited_edges: &mut HashSet<(usize, usize)>,
) -> Option<PixelCourse> {
    let mut pixels = vec![start, first];
    visited_edges.insert(ordered_edge(start, first));
    let mut previous = start;
    let mut current = first;
    let mut guard = 0;
    while degrees[current] == 2
        && !is_boundary_index(current, width, height)
        && guard < adjacency.len()
    {
        guard += 1;
        let next_candidates = adjacency[current]
            .iter()
            .copied()
            .filter(|neighbor| *neighbor != previous)
            .collect::<Vec<_>>();
        let Some(next) = best_continuation(previous, current, &next_candidates, width) else {
            break;
        };
        let edge = ordered_edge(current, next);
        if visited_edges.contains(&edge) {
            break;
        }
        visited_edges.insert(edge);
        previous = current;
        current = next;
        pixels.push(current);
    }
    (pixels.len() >= 2).then_some(PixelCourse { pixels })
}

fn best_continuation(
    previous: usize,
    current: usize,
    candidates: &[usize],
    width: usize,
) -> Option<usize> {
    candidates.iter().copied().max_by(|left, right| {
        continuation_score(previous, current, *left, width)
            .total_cmp(&continuation_score(previous, current, *right, width))
    })
}

fn continuation_score(previous: usize, current: usize, candidate: usize, width: usize) -> f64 {
    let incoming_x = (current % width) as f64 - (previous % width) as f64;
    let incoming_y = (current / width) as f64 - (previous / width) as f64;
    let outgoing_x = (candidate % width) as f64 - (current % width) as f64;
    let outgoing_y = (candidate / width) as f64 - (current / width) as f64;
    let denominator = incoming_x.hypot(incoming_y) * outgoing_x.hypot(outgoing_y);
    if denominator <= f64::EPSILON {
        0.0
    } else {
        (incoming_x * outgoing_x + incoming_y * outgoing_y) / denominator
    }
}

fn add_course_to_map(
    map: &mut RidgeMap,
    contact_confidence: &[f64],
    width: usize,
    from: RidgeNodeId,
    to: RidgeNodeId,
    pixels: &[usize],
) {
    let support_pixel_count = pixels.len();
    let inferred_fraction = 0.0;
    let sample_inferred = vec![false; pixels.len()];
    let mean_contact = if pixels.is_empty() {
        None
    } else {
        Some(
            pixels
                .iter()
                .map(|pixel| contact_confidence[*pixel])
                .sum::<f64>()
                / pixels.len() as f64,
        )
    };
    let confidence = mean_contact.unwrap_or(0.0);
    let polyline = pixels
        .iter()
        .map(|pixel| RidgePoint::new((*pixel % width) as f64, (*pixel / width) as f64))
        .collect();
    map.add_course(
        from,
        to,
        polyline,
        RidgeCourseKind::ObservedSkeleton,
        RidgeTopologyRole::Core,
        confidence,
        RidgeCourseEvidence {
            mean_contact,
            support_pixel_count,
            inferred_fraction,
            sample_inferred,
            ..RidgeCourseEvidence::default()
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn add_scaled_course_to_map(
    map: &mut RidgeMap,
    contact_confidence: &[f64],
    source_width: usize,
    source_height: usize,
    high_res_width: usize,
    scale: usize,
    from: RidgeNodeId,
    to: RidgeNodeId,
    pixels: &[usize],
) {
    let support_pixel_count = pixels.len();
    let inferred_fraction = 0.0;
    let sample_inferred = vec![false; pixels.len()];
    let mean_contact = if pixels.is_empty() {
        None
    } else {
        Some(
            pixels
                .iter()
                .map(|pixel| {
                    contact_confidence[scaled_source_index(
                        *pixel,
                        high_res_width,
                        source_width,
                        source_height,
                        scale,
                    )]
                })
                .sum::<f64>()
                / pixels.len() as f64,
        )
    };
    let confidence = mean_contact.unwrap_or(0.0);
    let polyline = pixels
        .iter()
        .map(|pixel| {
            scaled_point(
                *pixel % high_res_width,
                *pixel / high_res_width,
                source_width,
                source_height,
                scale,
            )
        })
        .collect();
    map.add_course(
        from,
        to,
        polyline,
        RidgeCourseKind::ObservedSkeleton,
        RidgeTopologyRole::Core,
        confidence,
        RidgeCourseEvidence {
            mean_contact,
            support_pixel_count,
            inferred_fraction,
            sample_inferred,
            ..RidgeCourseEvidence::default()
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn add_cycle_courses(
    map: &mut RidgeMap,
    skeleton: &[bool],
    contact_confidence: &[f64],
    adjacency: &[Vec<usize>],
    degrees: &[usize],
    visited_edges: &mut HashSet<(usize, usize)>,
    width: usize,
    height: usize,
) {
    for seed in 0..skeleton.len() {
        if !skeleton[seed] || degrees[seed] != 2 || is_boundary_index(seed, width, height) {
            continue;
        }
        let neighbors = &adjacency[seed];
        if neighbors
            .iter()
            .all(|neighbor| visited_edges.contains(&ordered_edge(seed, *neighbor)))
        {
            continue;
        }
        let anchor_a = map.add_node(
            RidgeNodeKind::ProjectionAnchor,
            RidgePoint::new((seed % width) as f64, (seed / width) as f64),
            contact_confidence[seed],
            boundary_side(seed % width, seed / width, width, height),
        );
        let Some(first) = neighbors
            .iter()
            .copied()
            .find(|neighbor| !visited_edges.contains(&ordered_edge(seed, *neighbor)))
        else {
            continue;
        };
        let Some(course) = trace_course(
            adjacency,
            degrees,
            width,
            height,
            seed,
            first,
            visited_edges,
        ) else {
            continue;
        };
        let end = *course.pixels.last().unwrap_or(&seed);
        let anchor_b = map.add_node(
            RidgeNodeKind::ProjectionAnchor,
            RidgePoint::new((end % width) as f64, (end / width) as f64),
            contact_confidence[end],
            boundary_side(end % width, end / width, width, height),
        );
        add_course_to_map(
            map,
            contact_confidence,
            width,
            anchor_a,
            anchor_b,
            &course.pixels,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn add_scaled_cycle_courses(
    map: &mut RidgeMap,
    skeleton: &[bool],
    contact_confidence: &[f64],
    adjacency: &[Vec<usize>],
    degrees: &[usize],
    visited_edges: &mut HashSet<(usize, usize)>,
    source_width: usize,
    source_height: usize,
    high_res_width: usize,
    high_res_height: usize,
    scale: usize,
) {
    for seed in 0..skeleton.len() {
        if !skeleton[seed]
            || degrees[seed] != 2
            || is_boundary_index(seed, high_res_width, high_res_height)
        {
            continue;
        }
        let neighbors = &adjacency[seed];
        if neighbors
            .iter()
            .all(|neighbor| visited_edges.contains(&ordered_edge(seed, *neighbor)))
        {
            continue;
        }
        let seed_point = scaled_point(
            seed % high_res_width,
            seed / high_res_width,
            source_width,
            source_height,
            scale,
        );
        let seed_source =
            scaled_source_index(seed, high_res_width, source_width, source_height, scale);
        let anchor_a = map.add_node(
            RidgeNodeKind::ProjectionAnchor,
            seed_point,
            contact_confidence[seed_source],
            boundary_side(
                seed % high_res_width,
                seed / high_res_width,
                high_res_width,
                high_res_height,
            ),
        );
        let Some(first) = neighbors
            .iter()
            .copied()
            .find(|neighbor| !visited_edges.contains(&ordered_edge(seed, *neighbor)))
        else {
            continue;
        };
        let Some(course) = trace_course(
            adjacency,
            degrees,
            high_res_width,
            high_res_height,
            seed,
            first,
            visited_edges,
        ) else {
            continue;
        };
        let end = *course.pixels.last().unwrap_or(&seed);
        let end_point = scaled_point(
            end % high_res_width,
            end / high_res_width,
            source_width,
            source_height,
            scale,
        );
        let end_source =
            scaled_source_index(end, high_res_width, source_width, source_height, scale);
        let anchor_b = map.add_node(
            RidgeNodeKind::ProjectionAnchor,
            end_point,
            contact_confidence[end_source],
            boundary_side(
                end % high_res_width,
                end / high_res_width,
                high_res_width,
                high_res_height,
            ),
        );
        add_scaled_course_to_map(
            map,
            contact_confidence,
            source_width,
            source_height,
            high_res_width,
            scale,
            anchor_a,
            anchor_b,
            &course.pixels,
        );
    }
}

fn scaled_point(
    high_x: usize,
    high_y: usize,
    source_width: usize,
    source_height: usize,
    scale: usize,
) -> RidgePoint {
    let x = ((high_x as f64 + 0.5) / scale as f64 - 0.5).clamp(0.0, (source_width - 1) as f64);
    let y = ((high_y as f64 + 0.5) / scale as f64 - 0.5).clamp(0.0, (source_height - 1) as f64);
    RidgePoint::new(x, y)
}

fn scaled_source_index(
    high_index: usize,
    high_res_width: usize,
    source_width: usize,
    source_height: usize,
    scale: usize,
) -> usize {
    let x = ((high_index % high_res_width) / scale).min(source_width - 1);
    let y = ((high_index / high_res_width) / scale).min(source_height - 1);
    y * source_width + x
}

fn ordered_edge(first: usize, second: usize) -> (usize, usize) {
    if first < second {
        (first, second)
    } else {
        (second, first)
    }
}

fn boundary_side(x: usize, y: usize, width: usize, height: usize) -> Option<RidgeBoundarySide> {
    if y == 0 {
        Some(RidgeBoundarySide::Top)
    } else if x + 1 == width {
        Some(RidgeBoundarySide::Right)
    } else if y + 1 == height {
        Some(RidgeBoundarySide::Bottom)
    } else if x == 0 {
        Some(RidgeBoundarySide::Left)
    } else {
        None
    }
}

fn is_boundary_index(index: usize, width: usize, height: usize) -> bool {
    let x = index % width;
    let y = index / width;
    x == 0 || y == 0 || x + 1 == width || y + 1 == height
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_y_junction_builds_core_courses() {
        let width = 7;
        let height = 7;
        let mut skeleton = vec![false; width * height];
        for (x, y) in [(3, 3), (2, 2), (1, 1), (4, 2), (5, 1), (3, 4), (3, 5)] {
            skeleton[y * width + x] = true;
        }
        let confidence = vec![1.0; width * height];
        let map = ridge_map_from_skeleton(&skeleton, &skeleton, &confidence, width, height);
        assert_eq!(map.nodes.len(), 4);
        assert_eq!(map.courses.len(), 3);
        assert_eq!(
            map.courses
                .iter()
                .filter(|course| course.kind == RidgeCourseKind::ObservedSkeleton)
                .count(),
            3
        );
        let junction = map
            .nodes
            .iter()
            .find(|node| node.kind == RidgeNodeKind::Junction)
            .unwrap();
        assert_eq!(map.hard_topology_degree(junction.id), 3);
    }

    #[test]
    fn observed_boundary_course_stays_core_when_present_in_skeleton() {
        let width = 5;
        let height = 5;
        let mut skeleton = vec![false; width * height];
        for y in 0..5 {
            skeleton[y * width + 2] = true;
        }
        let confidence = vec![1.0; width * height];
        let map = ridge_map_from_skeleton(&skeleton, &skeleton, &confidence, width, height);
        assert_eq!(map.courses.len(), 1);
        assert_eq!(map.courses[0].kind, RidgeCourseKind::ObservedSkeleton);
        assert_eq!(map.courses[0].topology_role, RidgeTopologyRole::Core);
        assert_eq!(map.courses[0].evidence.inferred_fraction, 0.0);
    }

    #[test]
    fn effective_adjacency_suppresses_redundant_diagonal_shortcuts() {
        let width = 4;
        let height = 4;
        let mut skeleton = vec![false; width * height];
        for (x, y) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            skeleton[y * width + x] = true;
        }

        let adjacency = build_effective_adjacency(&skeleton, width, height);
        let top_left = width + 1;
        let top_right = width + 2;
        let bottom_left = 2 * width + 1;
        let bottom_right = 2 * width + 2;

        assert!(adjacency[top_left].contains(&top_right));
        assert!(adjacency[top_left].contains(&bottom_left));
        assert!(!adjacency[top_left].contains(&bottom_right));
        assert!(!adjacency[top_right].contains(&bottom_left));
    }

    #[test]
    fn near_boundary_endpoint_supported_by_binary_is_reclassified_as_boundary_exit() {
        let width = 8;
        let height = 7;
        let mut skeleton = vec![false; width * height];
        for x in 2..=4 {
            skeleton[3 * width + x] = true;
        }
        let mut topology_binary = skeleton.clone();
        topology_binary[3 * width] = true;
        topology_binary[3 * width + 1] = true;
        let confidence = vec![1.0; width * height];

        let map = ridge_map_from_skeleton(&skeleton, &topology_binary, &confidence, width, height);

        let boundary_exit = map
            .nodes
            .iter()
            .find(|node| {
                node.kind == RidgeNodeKind::BoundaryExit
                    && node.boundary_side == Some(RidgeBoundarySide::Left)
            })
            .expect("left near-boundary endpoint should be reclassified");
        assert_eq!(boundary_exit.position, RidgePoint::new(2.0, 3.0));
        assert!(
            map.nodes
                .iter()
                .any(|node| node.kind == RidgeNodeKind::Endpoint
                    && node.position == RidgePoint::new(4.0, 3.0)),
            "right endpoint lacks binary support to the border and should stay ordinary"
        );
    }

    #[test]
    fn effective_adjacency_keeps_only_one_edge_for_stair_step() {
        let width = 4;
        let height = 4;
        let mut skeleton = vec![false; width * height];
        for (x, y) in [(1, 1), (2, 1), (2, 2)] {
            skeleton[y * width + x] = true;
        }

        let adjacency = build_effective_adjacency(&skeleton, width, height);
        let top_left = width + 1;
        let top_right = width + 2;
        let bottom_right = 2 * width + 2;

        assert!(adjacency[top_left].contains(&top_right));
        assert!(adjacency[top_right].contains(&bottom_right));
        assert!(!adjacency[top_left].contains(&bottom_right));
        assert_eq!(adjacency[top_right].len(), 2);
    }

    #[test]
    fn effective_adjacency_keeps_pure_diagonal_touch() {
        let width = 4;
        let height = 4;
        let mut skeleton = vec![false; width * height];
        for (x, y) in [(1, 1), (2, 2)] {
            skeleton[y * width + x] = true;
        }

        let adjacency = build_effective_adjacency(&skeleton, width, height);
        let top_left = width + 1;
        let bottom_right = 2 * width + 2;

        assert!(adjacency[top_left].contains(&bottom_right));
        assert_eq!(adjacency[top_left].len(), 1);
        assert_eq!(adjacency[bottom_right].len(), 1);
    }
}
