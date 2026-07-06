use std::collections::{HashSet, VecDeque};

use crate::{SimilarityTransform, angle_diff};

use super::MosaicEdge;

#[derive(Clone, Copy)]
pub(super) struct Arc {
    pub(super) neighbor: usize,
    pub(super) transform: SimilarityTransform,
}

pub(super) fn accepted_adjacency(node_count: usize, edges: &[MosaicEdge]) -> Vec<Vec<Arc>> {
    let mut adjacency = vec![Vec::new(); node_count];
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    for edge in accepted {
        if edge.a < node_count && edge.b < node_count {
            adjacency[edge.a].push(Arc {
                neighbor: edge.b,
                transform: edge.transform_ab.inverse(),
            });
            adjacency[edge.b].push(Arc {
                neighbor: edge.a,
                transform: edge.transform_ab,
            });
        }
    }
    adjacency
}

#[must_use]
pub fn predicted_transform_between(
    node_count: usize,
    edges: &[MosaicEdge],
    start: usize,
    target: usize,
) -> Option<SimilarityTransform> {
    predicted_transform_between_adjacency(&accepted_adjacency(node_count, edges), start, target)
}

fn predicted_transform_between_adjacency(
    adjacency: &[Vec<Arc>],
    start: usize,
    target: usize,
) -> Option<SimilarityTransform> {
    predicted_transform_between_adjacency_with_depth(adjacency, start, target)
        .map(|(transform, _)| transform)
}

pub(super) fn predicted_transform_between_adjacency_with_depth(
    adjacency: &[Vec<Arc>],
    start: usize,
    target: usize,
) -> Option<(SimilarityTransform, usize)> {
    if start >= adjacency.len() || target >= adjacency.len() {
        return None;
    }
    let mut queue = VecDeque::from([(start, SimilarityTransform::IDENTITY, 0)]);
    let mut seen = HashSet::from([start]);
    while let Some((current, start_to_current, depth)) = queue.pop_front() {
        if current == target {
            return Some((start_to_current, depth));
        }
        for arc in &adjacency[current] {
            if seen.insert(arc.neighbor) {
                queue.push_back((
                    arc.neighbor,
                    start_to_current.compose(arc.transform),
                    depth + 1,
                ));
            }
        }
    }
    None
}

pub(super) fn relative_component_poses(
    component: &[usize],
    adjacency: &[Vec<Arc>],
) -> Vec<Option<SimilarityTransform>> {
    let mut poses = vec![None; adjacency.len()];
    let Some(&anchor) = component.first() else {
        return poses;
    };
    let members: HashSet<_> = component.iter().copied().collect();
    poses[anchor] = Some(SimilarityTransform::IDENTITY);
    let mut queue = VecDeque::from([anchor]);
    while let Some(current) = queue.pop_front() {
        for arc in &adjacency[current] {
            if members.contains(&arc.neighbor) && poses[arc.neighbor].is_none() {
                poses[arc.neighbor] = Some(poses[current].unwrap().compose(arc.transform));
                queue.push_back(arc.neighbor);
            }
        }
    }
    poses
}

/// Return accepted-edge components, largest first and then by smallest node ID.
#[must_use]
pub fn connected_components(node_count: usize, edges: &[MosaicEdge]) -> Vec<Vec<usize>> {
    connected_components_from_adjacency(&accepted_adjacency(node_count, edges))
}

pub(super) fn connected_components_from_adjacency(adjacency: &[Vec<Arc>]) -> Vec<Vec<usize>> {
    let mut seen = HashSet::new();
    let mut components = Vec::new();
    for node in 0..adjacency.len() {
        if !seen.insert(node) {
            continue;
        }
        let mut queue = VecDeque::from([node]);
        let mut component = Vec::new();
        while let Some(current) = queue.pop_front() {
            component.push(current);
            for arc in &adjacency[current] {
                if seen.insert(arc.neighbor) {
                    queue.push_back(arc.neighbor);
                }
            }
        }
        component.sort_unstable();
        components.push(component);
    }
    components.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| left[0].cmp(&right[0]))
    });
    components
}

pub(super) fn sort_edge_indices(indices: &mut [usize], edges: &[MosaicEdge]) {
    indices.sort_by(|left, right| edges[*right].score.total_cmp(&edges[*left].score));
}

#[must_use]
pub fn transform_angle_error_degrees(
    first: SimilarityTransform,
    second: SimilarityTransform,
) -> f64 {
    angle_diff(first.angle, second.angle).abs().to_degrees()
}

#[must_use]
pub fn transform_translation_error(first: SimilarityTransform, second: SimilarityTransform) -> f64 {
    (first.tx - second.tx).hypot(first.ty - second.ty)
}
