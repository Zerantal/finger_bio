use std::collections::HashSet;

use finger_bio_core::SimilarityTransform;

use super::FrameInput;

const COURSE_SAMPLE_SPACING: f64 = 6.0;
const TANGENT_WINDOW: f64 = 3.0;
const MIN_COURSE_LENGTH: f64 = 4.0;
pub(super) const RIDGE_FLOW_MAX_POSITION_ERROR: f64 = 5.0;
pub(super) const RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES: f64 = 25.0;

#[derive(Clone, Debug)]
pub(super) struct RidgeCourseVector {
    pub(super) course_id: usize,
    pub(super) sample_id: usize,
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) angle: f64,
    pub(super) coherence: f64,
    pub(super) arc_length: f64,
    pub(super) normalized_arc_length: f64,
    pub(super) course_length: f64,
    pub(super) curvature: f64,
    pub(super) pixel_count: usize,
    pub(super) start_degree: usize,
    pub(super) end_degree: usize,
}

#[derive(Clone, Debug)]
pub(super) struct RidgeFlowCandidate {
    pub(super) score: f64,
    pub(super) a_index: usize,
    pub(super) b_index: usize,
    pub(super) position_error: f64,
    pub(super) angle_error: f64,
    pub(super) coherence: f64,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub(super) struct RidgeFlowSummary {
    pub(super) a_vectors: usize,
    pub(super) b_vectors: usize,
    pub(super) matches: usize,
    pub(super) match_ratio_a: f64,
    pub(super) match_ratio_b: f64,
    pub(super) weighted_support: f64,
    pub(super) mean_position_error: f64,
    pub(super) mean_angle_error_degrees: f64,
    pub(super) mean_match_coherence: f64,
}

pub(super) fn ridge_course_vectors(frame: &FrameInput) -> Vec<RidgeCourseVector> {
    let width = frame.topology_skeleton.width();
    let height = frame.topology_skeleton.height();
    let skeleton = frame
        .topology_skeleton
        .pixels()
        .iter()
        .map(|value| *value > 0)
        .collect::<Vec<_>>();
    let degrees = skeleton_degrees(&skeleton, width, height);
    let courses = skeleton_courses(&skeleton, &degrees, width, height);
    let mut samples = Vec::new();
    let mut exported_course_id = 0;
    for course in &courses {
        let cumulative = cumulative_lengths(course, width);
        let Some(course_length) = cumulative.last().copied() else {
            continue;
        };
        if course_length < MIN_COURSE_LENGTH {
            continue;
        }
        let sample_positions = sample_positions(course_length);
        for (sample_id, arc_length) in sample_positions.into_iter().enumerate() {
            let (x, y) = interpolate_course_point(course, &cumulative, width, arc_length);
            let before = (arc_length - TANGENT_WINDOW).max(0.0);
            let after = (arc_length + TANGENT_WINDOW).min(course_length);
            let (before_x, before_y) = interpolate_course_point(course, &cumulative, width, before);
            let (after_x, after_y) = interpolate_course_point(course, &cumulative, width, after);
            let angle = (after_y - before_y)
                .atan2(after_x - before_x)
                .rem_euclid(std::f64::consts::PI);
            let curvature = course_curvature(course, &cumulative, width, arc_length, course_length);
            let nearest_x = x.round().clamp(0.0, (width - 1) as f64) as usize;
            let nearest_y = y.round().clamp(0.0, (height - 1) as f64) as usize;
            let nearest = nearest_y * width + nearest_x;
            samples.push(RidgeCourseVector {
                course_id: exported_course_id,
                sample_id,
                x,
                y,
                angle,
                coherence: frame
                    .topology_coherence
                    .get(nearest)
                    .copied()
                    .unwrap_or(0.0),
                arc_length,
                normalized_arc_length: if course_length > 0.0 {
                    arc_length / course_length
                } else {
                    0.0
                },
                course_length,
                curvature,
                pixel_count: course.len(),
                start_degree: degrees[*course.first().unwrap_or(&0)],
                end_degree: degrees[*course.last().unwrap_or(&0)],
            });
        }
        exported_course_id += 1;
    }
    samples
}

pub(super) fn ridge_flow_summary(
    first: &[RidgeCourseVector],
    second: &[RidgeCourseVector],
    transform: SimilarityTransform,
) -> RidgeFlowSummary {
    let matches = ridge_flow_matches(first, second, transform);
    summarize_ridge_flow(first.len(), second.len(), &matches)
}

pub(super) fn ridge_flow_matches(
    first: &[RidgeCourseVector],
    second: &[RidgeCourseVector],
    transform: SimilarityTransform,
) -> Vec<RidgeFlowCandidate> {
    let max_angle_error = RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES.to_radians();
    let mut candidates = Vec::new();
    for (a_index, first_vector) in first.iter().enumerate() {
        let (predicted_x, predicted_y) = transform.transform_point(first_vector.x, first_vector.y);
        let predicted_angle =
            (first_vector.angle + transform.angle).rem_euclid(std::f64::consts::PI);
        for (b_index, second_vector) in second.iter().enumerate() {
            let position_error =
                (predicted_x - second_vector.x).hypot(predicted_y - second_vector.y);
            if position_error > RIDGE_FLOW_MAX_POSITION_ERROR {
                continue;
            }
            let angle_error = axial_angle_delta(predicted_angle, second_vector.angle);
            if angle_error > max_angle_error {
                continue;
            }
            let coherence =
                (first_vector.coherence.max(0.0) * second_vector.coherence.max(0.0)).sqrt();
            let normalized_position = position_error / RIDGE_FLOW_MAX_POSITION_ERROR;
            let normalized_angle = angle_error / max_angle_error;
            candidates.push(RidgeFlowCandidate {
                score: normalized_position + normalized_angle,
                a_index,
                b_index,
                position_error,
                angle_error,
                coherence,
            });
        }
    }
    candidates.sort_by(|left, right| left.score.total_cmp(&right.score));
    let mut used_first = vec![false; first.len()];
    let mut used_second = vec![false; second.len()];
    let mut matches = Vec::new();
    for candidate in candidates {
        if used_first[candidate.a_index] || used_second[candidate.b_index] {
            continue;
        }
        used_first[candidate.a_index] = true;
        used_second[candidate.b_index] = true;
        matches.push(candidate);
    }
    matches
}

fn summarize_ridge_flow(
    a_vectors: usize,
    b_vectors: usize,
    matches: &[RidgeFlowCandidate],
) -> RidgeFlowSummary {
    let match_count = matches.len();
    let max_angle_error = RIDGE_FLOW_MAX_ANGLE_ERROR_DEGREES.to_radians();
    let weighted_support = matches
        .iter()
        .map(|candidate| {
            let position_weight =
                (1.0 - candidate.position_error / RIDGE_FLOW_MAX_POSITION_ERROR).clamp(0.0, 1.0);
            let angle_weight = (1.0 - candidate.angle_error / max_angle_error).clamp(0.0, 1.0);
            position_weight * angle_weight * candidate.coherence
        })
        .sum();
    RidgeFlowSummary {
        a_vectors,
        b_vectors,
        matches: match_count,
        match_ratio_a: ratio(match_count, a_vectors),
        match_ratio_b: ratio(match_count, b_vectors),
        weighted_support,
        mean_position_error: mean(matches.iter().map(|candidate| candidate.position_error)),
        mean_angle_error_degrees: mean(
            matches
                .iter()
                .map(|candidate| candidate.angle_error.to_degrees()),
        ),
        mean_match_coherence: mean(matches.iter().map(|candidate| candidate.coherence)),
    }
}

fn skeleton_courses(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
) -> Vec<Vec<usize>> {
    let mut visited_edges = HashSet::new();
    let mut courses = Vec::new();
    for seed in skeleton_nodes(skeleton, degrees) {
        if degrees[seed] == 2 {
            continue;
        }
        for neighbor in skeleton_neighbors(skeleton, width, height, seed) {
            if visited_edges.contains(&edge_key(seed, neighbor)) {
                continue;
            }
            let course = trace_course(skeleton, degrees, width, height, seed, neighbor);
            mark_course_edges(&course, &mut visited_edges);
            if course.len() >= 2 {
                courses.push(course);
            }
        }
    }

    for seed in skeleton_nodes(skeleton, degrees) {
        for neighbor in skeleton_neighbors(skeleton, width, height, seed) {
            if visited_edges.contains(&edge_key(seed, neighbor)) {
                continue;
            }
            let course = trace_course(skeleton, degrees, width, height, seed, neighbor);
            mark_course_edges(&course, &mut visited_edges);
            if course.len() >= 2 {
                courses.push(course);
            }
        }
    }
    courses
}

fn trace_course(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
    start: usize,
    next: usize,
) -> Vec<usize> {
    let mut course = vec![start];
    let mut previous = start;
    let mut current = next;
    let max_steps = skeleton.len() + 1;
    for _ in 0..max_steps {
        course.push(current);
        if current != start && degrees[current] != 2 {
            break;
        }
        let candidates = skeleton_neighbors(skeleton, width, height, current)
            .into_iter()
            .filter(|neighbor| *neighbor != previous)
            .collect::<Vec<_>>();
        let Some(candidate) = candidates.first().copied() else {
            break;
        };
        if candidate == start {
            course.push(candidate);
            break;
        }
        previous = current;
        current = candidate;
    }
    course
}

fn skeleton_degrees(skeleton: &[bool], width: usize, height: usize) -> Vec<usize> {
    (0..skeleton.len())
        .map(|index| skeleton_neighbors(skeleton, width, height, index).len())
        .collect()
}

fn skeleton_nodes<'a>(
    skeleton: &'a [bool],
    degrees: &'a [usize],
) -> impl Iterator<Item = usize> + 'a {
    skeleton
        .iter()
        .zip(degrees)
        .enumerate()
        .filter_map(|(index, (keep, degree))| (*keep && *degree > 0).then_some(index))
}

fn skeleton_neighbors(skeleton: &[bool], width: usize, height: usize, index: usize) -> Vec<usize> {
    if !skeleton[index] {
        return Vec::new();
    }
    let x = index % width;
    let y = index / width;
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
            let neighbor = sample_y * width + sample_x;
            if skeleton[neighbor] {
                neighbors.push(neighbor);
            }
        }
    }
    neighbors
}

fn mark_course_edges(course: &[usize], visited_edges: &mut HashSet<(usize, usize)>) {
    for pair in course.windows(2) {
        visited_edges.insert(edge_key(pair[0], pair[1]));
    }
}

fn edge_key(first: usize, second: usize) -> (usize, usize) {
    if first <= second {
        (first, second)
    } else {
        (second, first)
    }
}

fn cumulative_lengths(course: &[usize], width: usize) -> Vec<f64> {
    let mut cumulative = Vec::with_capacity(course.len());
    cumulative.push(0.0);
    for pair in course.windows(2) {
        let (x0, y0) = index_xy(pair[0], width);
        let (x1, y1) = index_xy(pair[1], width);
        cumulative.push(cumulative.last().copied().unwrap_or(0.0) + (x1 - x0).hypot(y1 - y0));
    }
    cumulative
}

fn sample_positions(course_length: f64) -> Vec<f64> {
    if course_length <= COURSE_SAMPLE_SPACING {
        return vec![course_length * 0.5];
    }
    let mut positions = Vec::new();
    let mut position = COURSE_SAMPLE_SPACING * 0.5;
    while position < course_length {
        positions.push(position);
        position += COURSE_SAMPLE_SPACING;
    }
    positions
}

fn interpolate_course_point(
    course: &[usize],
    cumulative: &[f64],
    width: usize,
    arc_length: f64,
) -> (f64, f64) {
    let segment = cumulative
        .windows(2)
        .position(|span| arc_length <= span[1])
        .unwrap_or_else(|| cumulative.len().saturating_sub(2));
    let start_length = cumulative[segment];
    let end_length = cumulative[segment + 1];
    let fraction = if end_length > start_length {
        (arc_length - start_length) / (end_length - start_length)
    } else {
        0.0
    }
    .clamp(0.0, 1.0);
    let (x0, y0) = index_xy(course[segment], width);
    let (x1, y1) = index_xy(course[segment + 1], width);
    (x0 + (x1 - x0) * fraction, y0 + (y1 - y0) * fraction)
}

fn course_curvature(
    course: &[usize],
    cumulative: &[f64],
    width: usize,
    arc_length: f64,
    course_length: f64,
) -> f64 {
    let before = (arc_length - TANGENT_WINDOW).max(0.0);
    let middle = arc_length.clamp(0.0, course_length);
    let after = (arc_length + TANGENT_WINDOW).min(course_length);
    let (x0, y0) = interpolate_course_point(course, cumulative, width, before);
    let (x1, y1) = interpolate_course_point(course, cumulative, width, middle);
    let (x2, y2) = interpolate_course_point(course, cumulative, width, after);
    let first = (y1 - y0).atan2(x1 - x0);
    let second = (y2 - y1).atan2(x2 - x1);
    axial_angle_delta(first, second) / (after - before).max(1.0)
}

fn axial_angle_delta(first: f64, second: f64) -> f64 {
    let mut delta = (first - second).rem_euclid(std::f64::consts::PI);
    if delta > std::f64::consts::FRAC_PI_2 {
        delta = std::f64::consts::PI - delta;
    }
    delta.abs()
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut count = 0;
    let mut sum = 0.0;
    for value in values {
        count += 1;
        sum += value;
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

fn index_xy(index: usize, width: usize) -> (f64, f64) {
    ((index % width) as f64, (index / width) as f64)
}
