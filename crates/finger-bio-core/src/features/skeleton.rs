use std::collections::VecDeque;
use std::f64::consts::PI;

use super::{PATCH_RADIUS, PATCH_SIDE};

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

pub(super) fn skeletonize_binary(binary: &[bool], width: usize, height: usize) -> Vec<bool> {
    let padded_width = width + 2;
    let padded_height = height + 2;
    let mut skeleton = vec![false; padded_width * padded_height];
    for y in 0..height {
        for x in 0..width {
            skeleton[(y + 1) * padded_width + x + 1] = binary[y * width + x];
        }
    }
    loop {
        let removed_step1 = thinning_pass_binary(&mut skeleton, padded_width, padded_height, true);
        let removed_step2 = thinning_pass_binary(&mut skeleton, padded_width, padded_height, false);
        if removed_step1 + removed_step2 == 0 {
            break;
        }
    }
    let mut cropped = vec![false; width * height];
    for y in 0..height {
        for x in 0..width {
            cropped[y * width + x] = skeleton[(y + 1) * padded_width + x + 1];
        }
    }
    cropped
}

fn thinning_pass_binary(
    skeleton: &mut [bool],
    width: usize,
    height: usize,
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
            let neighbor_count = neighbors.iter().filter(|value| **value).count();
            if !(2..=6).contains(&neighbor_count) || binary_transition_count(&neighbors) != 1 {
                continue;
            }
            let north = neighbors[0];
            let east = neighbors[2];
            let south = neighbors[4];
            let west = neighbors[6];
            let removable = if first_subiteration {
                !(north && east && south) && !(east && south && west)
            } else {
                !(north && east && west) && !(north && south && west)
            };
            if removable {
                to_remove.push(index);
            }
        }
    }
    let removed = to_remove.len();
    for index in to_remove {
        skeleton[index] = false;
    }
    removed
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
    let removed = to_remove.len();
    for index in to_remove {
        skeleton[index] = false;
    }
    removed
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
}
