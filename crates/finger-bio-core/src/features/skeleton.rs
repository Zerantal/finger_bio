use std::collections::VecDeque;
use std::f64::consts::PI;

use super::{PATCH_RADIUS, PATCH_SIDE, TopologyThinningAlgorithm};

pub(super) fn remove_small_skeleton_components(
    skeleton: &mut [bool],
    width: usize,
    height: usize,
    minimum_pixels: usize,
) {
    let mut visited = vec![false; skeleton.len()];
    for seed in 0..skeleton.len() {
        if visited[seed] || !skeleton[seed] {
            continue;
        }
        let mut queue = VecDeque::from([seed]);
        let mut component = Vec::new();
        visited[seed] = true;
        while let Some(index) = queue.pop_front() {
            component.push(index);
            for neighbor in neighbor_indexes(width, height, index % width, index / width) {
                if !visited[neighbor] && skeleton[neighbor] {
                    visited[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
        if component.len() < minimum_pixels {
            for index in component {
                skeleton[index] = false;
            }
        }
    }
}

#[cfg(test)]
pub(super) fn prune_short_terminal_skeleton_branches(
    skeleton: &mut [bool],
    width: usize,
    height: usize,
    minimum_length: f64,
) {
    loop {
        let degrees = skeleton_degrees(skeleton, width, height);
        let mut removals = Vec::new();
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let start = y * width + x;
                if !skeleton[start] || degrees[start] != 1 {
                    continue;
                }
                let mut branch = vec![start];
                let mut previous = start;
                let Some(mut current) = neighbor_indexes(width, height, x, y)
                    .into_iter()
                    .find(|neighbor| skeleton[*neighbor])
                else {
                    continue;
                };
                let mut length = pixel_step_length(start, current, width);
                while degrees[current] == 2 && length < minimum_length {
                    branch.push(current);
                    let Some(next) =
                        neighbor_indexes(width, height, current % width, current / width)
                            .into_iter()
                            .find(|neighbor| skeleton[*neighbor] && *neighbor != previous)
                    else {
                        break;
                    };
                    previous = current;
                    current = next;
                    length += pixel_step_length(previous, current, width);
                }
                if length < minimum_length && degrees[current] >= 3 {
                    removals.extend(branch);
                }
            }
        }
        if removals.is_empty() {
            break;
        }
        removals.sort_unstable();
        removals.dedup();
        for index in removals {
            skeleton[index] = false;
        }
    }
}

pub(super) fn skeleton_degrees(skeleton: &[bool], width: usize, height: usize) -> Vec<usize> {
    let mut degrees = vec![0; skeleton.len()];
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !skeleton[index] {
                continue;
            }
            degrees[index] = neighbor_indexes(width, height, x, y)
                .into_iter()
                .filter(|neighbor| skeleton[*neighbor])
                .count();
        }
    }
    degrees
}

pub(super) fn neighbor_indexes(width: usize, height: usize, x: usize, y: usize) -> Vec<usize> {
    let mut neighbors = Vec::with_capacity(8);
    for dy in -1_isize..=1 {
        for dx in -1_isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let Some(sample_x) = x.checked_add_signed(dx) else {
                continue;
            };
            let Some(sample_y) = y.checked_add_signed(dy) else {
                continue;
            };
            if sample_x >= width || sample_y >= height {
                continue;
            }
            neighbors.push(sample_y * width + sample_x);
        }
    }
    neighbors
}

pub(super) fn pixel_step_length(first: usize, second: usize, width: usize) -> f64 {
    let first_x = (first % width) as f64;
    let first_y = (first / width) as f64;
    let second_x = (second % width) as f64;
    let second_y = (second / width) as f64;
    (second_x - first_x).hypot(second_y - first_y)
}

#[cfg(test)]
pub(super) fn topology_branch_directions(neighbors: &[bool; 8]) -> Vec<f64> {
    const OFFSETS: [(isize, isize); 8] = [
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
    ];
    (0..8)
        .filter(|index| neighbors[*index] && !neighbors[(*index + 7) % 8])
        .map(|index| {
            let (dx, dy) = OFFSETS[index];
            (dy as f64).atan2(dx as f64)
        })
        .collect()
}

pub(super) fn skeletonize_patch(binary: &[bool]) -> Vec<bool> {
    let mut skeleton = binary.to_vec();
    loop {
        let removed_step1 = thinning_pass(&mut skeleton, true);
        let removed_step2 = thinning_pass(&mut skeleton, false);
        if removed_step1 + removed_step2 == 0 {
            break;
        }
    }
    skeleton
}

const SKELETONIZATION_PADDING: usize = 4;
// const SKELETONIZATION_PADDING_MODE: SkeletonizationPaddingMode =
//     SkeletonizationPaddingMode::ReplicatedEdge;
const SKELETONIZATION_PADDING_MODE: SkeletonizationPaddingMode =
    SkeletonizationPaddingMode::BlackBorder;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
enum SkeletonizationPaddingMode {
    ReplicatedEdge,
    BlackBorder,
    WhiteBorder,
}

#[cfg(test)]
pub(super) fn skeletonize_binary(binary: &[bool], width: usize, height: usize) -> Vec<bool> {
    skeletonize_binary_with_algorithm(binary, width, height, TopologyThinningAlgorithm::ZhangSuen)
}

pub(super) struct ScaledSkeleton {
    pub skeleton: Vec<bool>,
    pub high_res_skeleton: Vec<bool>,
    pub high_res_width: usize,
    pub high_res_height: usize,
    pub scale: usize,
}

pub(super) fn skeletonize_binary_scaled(
    binary: &[bool],
    width: usize,
    height: usize,
    algorithm: TopologyThinningAlgorithm,
    scale: usize,
) -> ScaledSkeleton {
    let scale = scale.max(1);
    if scale == 1 {
        let skeleton = skeletonize_binary_with_algorithm(binary, width, height, algorithm);
        return ScaledSkeleton {
            high_res_skeleton: skeleton.clone(),
            skeleton,
            high_res_width: width,
            high_res_height: height,
            scale,
        };
    }
    let high_res_width = width * scale;
    let high_res_height = height * scale;
    let high_res_binary = upscale_binary_nearest(binary, width, height, scale);
    let high_res_skeleton = skeletonize_binary_with_algorithm(
        &high_res_binary,
        high_res_width,
        high_res_height,
        algorithm,
    );
    let skeleton = project_high_res_skeleton_to_source(&high_res_skeleton, width, height, scale);
    ScaledSkeleton {
        skeleton,
        high_res_skeleton,
        high_res_width,
        high_res_height,
        scale,
    }
}

pub(super) fn skeletonize_binary_with_algorithm(
    binary: &[bool],
    width: usize,
    height: usize,
    algorithm: TopologyThinningAlgorithm,
) -> Vec<bool> {
    let padded_width = width + SKELETONIZATION_PADDING * 2;
    let padded_height = height + SKELETONIZATION_PADDING * 2;
    let mut skeleton = padded_binary(binary, width, height, SKELETONIZATION_PADDING_MODE);
    loop {
        let removed_step1 =
            thinning_pass_binary(&mut skeleton, padded_width, padded_height, algorithm, true);
        let removed_step2 =
            thinning_pass_binary(&mut skeleton, padded_width, padded_height, algorithm, false);
        if removed_step1 + removed_step2 == 0 {
            break;
        }
    }
    let mut cropped = vec![false; width * height];
    for y in 0..height {
        for x in 0..width {
            cropped[y * width + x] = skeleton
                [(y + SKELETONIZATION_PADDING) * padded_width + x + SKELETONIZATION_PADDING];
        }
    }
    cropped
}

fn upscale_binary_nearest(binary: &[bool], width: usize, height: usize, scale: usize) -> Vec<bool> {
    debug_assert_eq!(binary.len(), width * height);
    let scaled_width = width * scale;
    let scaled_height = height * scale;
    let mut scaled = vec![false; scaled_width * scaled_height];
    for y in 0..scaled_height {
        let source_y = y / scale;
        for x in 0..scaled_width {
            scaled[y * scaled_width + x] = binary[source_y * width + x / scale];
        }
    }
    scaled
}

fn project_high_res_skeleton_to_source(
    high_res_skeleton: &[bool],
    width: usize,
    height: usize,
    scale: usize,
) -> Vec<bool> {
    let high_res_width = width * scale;
    let mut projected = vec![false; width * height];
    for (index, value) in high_res_skeleton.iter().enumerate() {
        if !*value {
            continue;
        }
        let x = (index % high_res_width) / scale;
        let y = (index / high_res_width) / scale;
        if x < width && y < height {
            projected[y * width + x] = true;
        }
    }
    projected
}

fn padded_binary(
    binary: &[bool],
    width: usize,
    height: usize,
    mode: SkeletonizationPaddingMode,
) -> Vec<bool> {
    match mode {
        SkeletonizationPaddingMode::ReplicatedEdge => {
            replicated_edge_padded_binary(binary, width, height)
        }
        SkeletonizationPaddingMode::BlackBorder => {
            black_border_padded_binary(binary, width, height)
        }
        SkeletonizationPaddingMode::WhiteBorder => {
            white_border_padded_binary(binary, width, height)
        }
    }
}

fn replicated_edge_padded_binary(binary: &[bool], width: usize, height: usize) -> Vec<bool> {
    debug_assert_eq!(binary.len(), width * height);
    let padded_width = width + SKELETONIZATION_PADDING * 2;
    let padded_height = height + SKELETONIZATION_PADDING * 2;
    let mut padded = vec![false; padded_width * padded_height];
    for padded_y in 0..padded_height {
        let source_y = padded_y
            .saturating_sub(SKELETONIZATION_PADDING)
            .min(height - 1);
        for padded_x in 0..padded_width {
            let source_x = padded_x
                .saturating_sub(SKELETONIZATION_PADDING)
                .min(width - 1);
            padded[padded_y * padded_width + padded_x] = binary[source_y * width + source_x];
        }
    }
    padded
}

fn black_border_padded_binary(binary: &[bool], width: usize, height: usize) -> Vec<bool> {
    constant_border_padded_binary(binary, width, height, false)
}

fn white_border_padded_binary(binary: &[bool], width: usize, height: usize) -> Vec<bool> {
    constant_border_padded_binary(binary, width, height, true)
}

fn constant_border_padded_binary(
    binary: &[bool],
    width: usize,
    height: usize,
    border_value: bool,
) -> Vec<bool> {
    debug_assert_eq!(binary.len(), width * height);
    let padded_width = width + SKELETONIZATION_PADDING * 2;
    let padded_height = height + SKELETONIZATION_PADDING * 2;
    let mut padded = vec![border_value; padded_width * padded_height];
    for y in 0..height {
        let source_row = y * width;
        let padded_row = (y + SKELETONIZATION_PADDING) * padded_width + SKELETONIZATION_PADDING;
        padded[padded_row..padded_row + width]
            .copy_from_slice(&binary[source_row..source_row + width]);
    }
    padded
}

fn thinning_pass_binary(
    skeleton: &mut [bool],
    width: usize,
    height: usize,
    algorithm: TopologyThinningAlgorithm,
    first_subiteration: bool,
) -> usize {
    let mut to_remove = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !skeleton[index] {
                continue;
            }
            let neighbors = neighbor_ring_at(skeleton, width, x, y);
            if thinning_candidate(algorithm, &neighbors, first_subiteration) {
                to_remove.push(index);
            }
        }
    }
    let mut removed = 0;
    for index in to_remove {
        let x = index % width;
        let y = index / width;
        if local_removal_preserves_connectivity(skeleton, width, height, x, y) {
            skeleton[index] = false;
            removed += 1;
        }
    }
    removed
}

fn thinning_candidate(
    algorithm: TopologyThinningAlgorithm,
    neighbors: &[bool; 8],
    first_subiteration: bool,
) -> bool {
    match algorithm {
        TopologyThinningAlgorithm::ZhangSuen => {
            let neighbor_count = neighbors.iter().filter(|value| **value).count();
            if !(2..=6).contains(&neighbor_count) || binary_transition_count(neighbors) != 1 {
                return false;
            }
            let north = neighbors[0];
            let east = neighbors[2];
            let south = neighbors[4];
            let west = neighbors[6];
            if first_subiteration {
                !(north && east && south) && !(east && south && west)
            } else {
                !(north && east && west) && !(north && south && west)
            }
        }
        TopologyThinningAlgorithm::GuoHall => {
            guo_hall_thinning_candidate(neighbors, first_subiteration)
        }
    }
}

fn guo_hall_thinning_candidate(neighbors: &[bool; 8], first_subiteration: bool) -> bool {
    let p2 = neighbors[0];
    let p3 = neighbors[1];
    let p4 = neighbors[2];
    let p5 = neighbors[3];
    let p6 = neighbors[4];
    let p7 = neighbors[5];
    let p8 = neighbors[6];
    let p9 = neighbors[7];
    let c = usize::from(!p2 && (p3 || p4))
        + usize::from(!p4 && (p5 || p6))
        + usize::from(!p6 && (p7 || p8))
        + usize::from(!p8 && (p9 || p2));
    if c != 1 {
        return false;
    }
    let n1 = usize::from(p9 || p2)
        + usize::from(p3 || p4)
        + usize::from(p5 || p6)
        + usize::from(p7 || p8);
    let n2 = usize::from(p2 || p3)
        + usize::from(p4 || p5)
        + usize::from(p6 || p7)
        + usize::from(p8 || p9);
    let n = n1.min(n2);
    if !(2..=3).contains(&n) {
        return false;
    }
    let m = if first_subiteration {
        (p6 || p7 || !p9) && p8
    } else {
        (p2 || p3 || !p5) && p4
    };
    !m
}

pub(super) fn neighbor_ring_at(binary: &[bool], width: usize, x: usize, y: usize) -> [bool; 8] {
    [
        binary[(y - 1) * width + x],
        binary[(y - 1) * width + x + 1],
        binary[y * width + x + 1],
        binary[(y + 1) * width + x + 1],
        binary[(y + 1) * width + x],
        binary[(y + 1) * width + x - 1],
        binary[y * width + x - 1],
        binary[(y - 1) * width + x - 1],
    ]
}

fn thinning_pass(skeleton: &mut [bool], first_subiteration: bool) -> usize {
    let mut to_remove = Vec::new();
    for y in 1..PATCH_SIDE - 1 {
        for x in 1..PATCH_SIDE - 1 {
            let index = y * PATCH_SIDE + x;
            if !skeleton[index] {
                continue;
            }
            let neighbors = neighbor_ring(skeleton, x, y);
            let neighbor_count = neighbors.iter().filter(|value| **value).count();
            if !(2..=6).contains(&neighbor_count) {
                continue;
            }
            if binary_transition_count(&neighbors) != 1 {
                continue;
            }
            let (north, north_east, east, south_east, south, south_west, west, north_west) = (
                neighbors[0],
                neighbors[1],
                neighbors[2],
                neighbors[3],
                neighbors[4],
                neighbors[5],
                neighbors[6],
                neighbors[7],
            );
            let removable = if first_subiteration {
                !(north && east && south) && !(east && south && west)
            } else {
                !(north && east && west) && !(north && south && west)
            };
            if removable {
                let _ = (north_east, south_east, south_west, north_west);
                to_remove.push(index);
            }
        }
    }
    let mut removed = 0;
    for index in to_remove {
        let x = index % PATCH_SIDE;
        let y = index / PATCH_SIDE;
        if local_removal_preserves_connectivity(skeleton, PATCH_SIDE, PATCH_SIDE, x, y) {
            skeleton[index] = false;
            removed += 1;
        }
    }
    removed
}

fn local_removal_preserves_connectivity(
    binary: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> bool {
    if x == 0 || y == 0 || x + 1 >= width || y + 1 >= height {
        return false;
    }
    let mut local = [[false; 3]; 3];
    for (local_y, sample_y) in (y - 1..=y + 1).enumerate() {
        for (local_x, sample_x) in (x - 1..=x + 1).enumerate() {
            local[local_y][local_x] = binary[sample_y * width + sample_x];
        }
    }
    if !local[1][1] {
        return false;
    }
    let before = local_component_count(&local);
    local[1][1] = false;
    let after = local_component_count(&local);
    after <= before
}

fn local_component_count(local: &[[bool; 3]; 3]) -> usize {
    let mut visited = [[false; 3]; 3];
    let mut components = 0;
    for y in 0..3 {
        for x in 0..3 {
            if visited[y][x] || !local[y][x] {
                continue;
            }
            components += 1;
            let mut stack = vec![(x, y)];
            visited[y][x] = true;
            while let Some((cx, cy)) = stack.pop() {
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let Some(nx) = cx.checked_add_signed(dx) else {
                            continue;
                        };
                        let Some(ny) = cy.checked_add_signed(dy) else {
                            continue;
                        };
                        if nx >= 3 || ny >= 3 || visited[ny][nx] || !local[ny][nx] {
                            continue;
                        }
                        visited[ny][nx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
        }
    }
    components
}

fn neighbor_ring(binary: &[bool], x: usize, y: usize) -> [bool; 8] {
    [
        binary[(y - 1) * PATCH_SIDE + x],
        binary[(y - 1) * PATCH_SIDE + x + 1],
        binary[y * PATCH_SIDE + x + 1],
        binary[(y + 1) * PATCH_SIDE + x + 1],
        binary[(y + 1) * PATCH_SIDE + x],
        binary[(y + 1) * PATCH_SIDE + x - 1],
        binary[y * PATCH_SIDE + x - 1],
        binary[(y - 1) * PATCH_SIDE + x - 1],
    ]
}

pub(super) fn binary_transition_count(neighbors: &[bool; 8]) -> usize {
    neighbors
        .iter()
        .zip(neighbors.iter().cycle().skip(1))
        .take(8)
        .filter(|(first, second)| !**first && **second)
        .count()
}

pub(super) fn skeleton_minutiae_sectors(skeleton: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let mut endings = vec![0.0; 8];
    let mut bifurcations = vec![0.0; 8];
    let center = PATCH_RADIUS as f64;
    for y in 1..PATCH_SIDE - 1 {
        for x in 1..PATCH_SIDE - 1 {
            if !skeleton[y * PATCH_SIDE + x] {
                continue;
            }
            let neighbors = neighbor_ring(skeleton, x, y);
            let crossing_number = binary_transition_count(&neighbors);
            if crossing_number != 1 && crossing_number != 3 {
                continue;
            }
            let dx = x as f64 - center;
            let dy = y as f64 - center;
            let sector = (((dy.atan2(dx).rem_euclid(2.0 * PI)) * 8.0 / (2.0 * PI)) as usize).min(7);
            if crossing_number == 1 {
                endings[sector] += 1.0;
            } else {
                bifurcations[sector] += 1.0;
            }
        }
    }
    let ending_norm = endings.iter().sum::<f64>().max(1.0);
    let bifurcation_norm = bifurcations.iter().sum::<f64>().max(1.0);
    for value in &mut endings {
        *value /= ending_norm;
    }
    for value in &mut bifurcations {
        *value /= bifurcation_norm;
    }
    (endings, bifurcations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_frame_skeletonization_thins_ridges_touching_frame_edge() {
        let width = 7;
        let height = 9;
        let mut binary = vec![false; width * height];
        for y in 0..height {
            for x in 2..=4 {
                binary[y * width + x] = true;
            }
        }

        let skeleton = skeletonize_binary(&binary, width, height);

        assert!(
            skeleton.iter().any(|value| *value),
            "skeleton should retain the ridge course"
        );
        assert!(skeleton[0..width].iter().filter(|value| **value).count() <= 1);
        assert!(
            skeleton[(height - 1) * width..height * width]
                .iter()
                .filter(|value| **value)
                .count()
                <= 1
        );
    }

    #[test]
    fn guo_hall_skeletonization_thins_a_solid_ridge() {
        let width = 9;
        let height = 9;
        let mut binary = vec![false; width * height];
        for y in 1..height - 1 {
            for x in 3..=5 {
                binary[y * width + x] = true;
            }
        }

        let skeleton = skeletonize_binary_with_algorithm(
            &binary,
            width,
            height,
            TopologyThinningAlgorithm::GuoHall,
        );

        assert!(
            skeleton.iter().filter(|value| **value).count()
                < binary.iter().filter(|value| **value).count()
        );
        for y in 2..height - 2 {
            assert!(
                (3..=5).any(|x| skeleton[y * width + x]),
                "row {y} should retain a centreline pixel"
            );
        }
    }

    #[test]
    fn skeletonization_padding_replicates_nearest_edge_pixels() {
        let width = 3;
        let height = 2;
        let binary = vec![
            true, false, false, //
            false, false, true,
        ];

        let padded = replicated_edge_padded_binary(&binary, width, height);
        let padded_width = width + SKELETONIZATION_PADDING * 2;
        let padded_height = height + SKELETONIZATION_PADDING * 2;

        assert!(padded[0]);
        assert!(!padded[SKELETONIZATION_PADDING + 1]);
        assert!(padded[(padded_height - 1) * padded_width + padded_width - 1]);
        assert_eq!(
            padded[SKELETONIZATION_PADDING * padded_width + SKELETONIZATION_PADDING],
            binary[0]
        );
        assert_eq!(
            padded[(SKELETONIZATION_PADDING + 1) * padded_width + SKELETONIZATION_PADDING + 2],
            binary[width + 2]
        );
    }

    #[test]
    fn skeletonization_padding_can_use_constant_black_border() {
        let width = 3;
        let height = 2;
        let binary = vec![
            true, false, false, //
            false, false, true,
        ];

        let padded = black_border_padded_binary(&binary, width, height);
        let padded_width = width + SKELETONIZATION_PADDING * 2;
        let padded_height = height + SKELETONIZATION_PADDING * 2;

        assert!(!padded[0]);
        assert!(!padded[padded_width - 1]);
        assert!(!padded[(padded_height - 1) * padded_width]);
        assert!(!padded[padded_height * padded_width - 1]);
        assert_eq!(
            padded[SKELETONIZATION_PADDING * padded_width + SKELETONIZATION_PADDING],
            binary[0]
        );
        assert_eq!(
            padded[(SKELETONIZATION_PADDING + 1) * padded_width + SKELETONIZATION_PADDING + 2],
            binary[width + 2]
        );
    }

    #[test]
    fn skeletonization_padding_can_use_constant_white_border() {
        let width = 3;
        let height = 2;
        let binary = vec![
            true, false, false, //
            false, false, true,
        ];

        let padded = white_border_padded_binary(&binary, width, height);
        let padded_width = width + SKELETONIZATION_PADDING * 2;
        let padded_height = height + SKELETONIZATION_PADDING * 2;

        assert!(padded[0]);
        assert!(padded[padded_width - 1]);
        assert!(padded[(padded_height - 1) * padded_width]);
        assert!(padded[padded_height * padded_width - 1]);
        assert_eq!(
            padded[SKELETONIZATION_PADDING * padded_width + SKELETONIZATION_PADDING],
            binary[0]
        );
        assert_eq!(
            padded[(SKELETONIZATION_PADDING + 1) * padded_width + SKELETONIZATION_PADDING + 2],
            binary[width + 2]
        );
    }
}
