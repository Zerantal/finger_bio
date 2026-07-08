use std::f64::consts::PI;

use crate::GrayImage;

use super::skeleton::{
    binary_transition_count, neighbor_indexes, neighbor_ring_at, pixel_step_length,
};
use super::topology_junctions::{
    SkeletonBranch, deduplicate_branch_directions, topology_bifurcation_analysis,
    topology_bifurcation_events, topology_bifurcation_signature,
    topology_missing_skeleton_junctions,
};
use super::{
    RidgeEndpointClass, RidgeTopologyEndpoint, RidgeTopologyEvent, RidgeTopologyKind,
    SoftTopologyEvent, SoftTopologyKind, TopologyExtraction, boolean_image,
    directional_angle_error, gabor_ridge_evidence, prune_short_terminal_skeleton_branches,
    remove_small_skeleton_components, ridge_center_candidates, skeletonize_binary, wrap_angle,
};

#[cfg(test)]
pub(super) fn extract_ridge_topology(
    gabor: &GrayImage,
    ridge_confidence: &[f64],
) -> TopologyExtraction {
    let orientation = super::orientation_and_coherence_default(gabor);
    extract_ridge_topology_with_orientation(
        gabor,
        ridge_confidence,
        ridge_confidence,
        orientation.orientations(),
        orientation.coherence(),
    )
}

pub(super) fn extract_ridge_topology_with_orientation(
    gabor: &GrayImage,
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
) -> TopologyExtraction {
    const MIN_EVENT_CONFIDENCE: f64 = 0.4;
    // Leave enough room for a small topology neighborhood. Events closer to
    // the sensor edge or a low-contact region are commonly manufactured by
    // the foreground boundary rather than the ridge flow.
    const MIN_BOUNDARY_DISTANCE: f64 = 5.0;
    let width = gabor.width();
    let height = gabor.height();
    let evidence = gabor_ridge_evidence(gabor, Some(ridge_coherence));
    let trace_mask = ridge_center_candidates(
        gabor,
        ridge_orientation,
        ridge_coherence,
        &evidence.hard_ridge,
    );
    // Hard topology follows continuous hard-ridge bands from the Gabor binary
    // evidence. The trace mask is retained as a stricter ridge-centre
    // diagnostic, but it is too brittle to be the primary hard skeleton: weak
    // but continuous bifurcation bridges can fail the local centre-minimum
    // test and become disjoint before topology is even measured.
    let mut skeleton = skeletonize_binary(&evidence.hard_ridge, width, height);
    remove_small_skeleton_components(&mut skeleton, width, height, 4);
    prune_short_terminal_skeleton_branches(&mut skeleton, width, height, 5.0);
    let (junction_candidates, mut junction_rejections) =
        topology_bifurcation_analysis(&skeleton, contact_confidence, width, height, false);
    let trace_junction_candidates = junction_candidates.clone();
    let endpoints =
        classify_topology_endpoints(&skeleton, ridge_confidence, ridge_coherence, width, height);
    let soft_topology = extract_soft_topology_events(
        &endpoints,
        &skeleton,
        &evidence.hard_ridge,
        &evidence.uncertain,
        width,
        height,
    );
    // The relaxed pass intentionally skeletonizes the broader dark Gabor
    // ridge band instead of applying the stricter ridge-centre test. Weak
    // bifurcation bridges can be visibly present in the Gabor image while
    // failing the centre-minimum contrast test; those belong in soft topology
    // as anomaly hypotheses rather than in the hard skeleton.
    let mut relaxed_skeleton = skeletonize_binary(&evidence.relaxed_ridge, width, height);
    remove_small_skeleton_components(&mut relaxed_skeleton, width, height, 4);
    let relaxed_junction_candidates =
        topology_bifurcation_events(&relaxed_skeleton, ridge_confidence, width, height, false);
    let (missing_skeleton_junctions, missing_skeleton_rejections) =
        topology_missing_skeleton_junctions(
            &skeleton,
            &evidence.relaxed_ridge,
            ridge_confidence,
            contact_confidence,
            width,
            height,
            &junction_candidates,
        );
    junction_rejections.extend(missing_skeleton_rejections);
    let mut soft_topology = soft_topology;
    soft_topology.extend(soft_junction_events_from_relaxed_candidates(
        &relaxed_junction_candidates,
        &soft_topology,
        &junction_candidates,
    ));
    soft_topology.extend(soft_junction_events_from_relaxed_candidates(
        &missing_skeleton_junctions,
        &soft_topology,
        &junction_candidates,
    ));
    let soft_topology = suppress_nearby_soft_events(soft_topology, 4.0);
    let mut events = hard_ending_events(
        &endpoints,
        ridge_confidence,
        width,
        height,
        MIN_EVENT_CONFIDENCE,
        MIN_BOUNDARY_DISTANCE,
    );
    events.extend(junction_candidates.clone());
    let mut events = suppress_nearby_topology_events(events, 3.0);
    events.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
            .then_with(|| topology_kind_order(left.kind).cmp(&topology_kind_order(right.kind)))
    });
    TopologyExtraction {
        binary: boolean_image(width, height, &evidence.hard_ridge),
        uncertainty: boolean_image(width, height, &evidence.uncertain),
        skeleton: boolean_image(width, height, &skeleton),
        junction_candidates,
        junction_rejections,
        trace_mask: boolean_image(width, height, &trace_mask),
        trace_junction_candidates,
        endpoints,
        soft_topology,
        topology: events,
    }
}

fn topology_kind_order(kind: RidgeTopologyKind) -> usize {
    match kind {
        RidgeTopologyKind::Ending => 0,
        RidgeTopologyKind::Bifurcation => 1,
        RidgeTopologyKind::Gap => 2,
    }
}

fn classify_topology_endpoints(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    ridge_coherence: &[f64],
    width: usize,
    height: usize,
) -> Vec<RidgeTopologyEndpoint> {
    let mut endpoints = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !skeleton[index]
                || binary_transition_count(&neighbor_ring_at(skeleton, width, x, y)) != 1
            {
                continue;
            }
            let Some(inward_direction) =
                endpoint_course_direction(skeleton, width, height, x, y, 8)
            else {
                continue;
            };
            let outward_direction = wrap_angle(inward_direction + PI);
            let geometric_boundary = x.min(y).min(width - 1 - x).min(height - 1 - y);
            let class = if geometric_boundary <= 2 {
                RidgeEndpointClass::BorderTruncated
            } else {
                RidgeEndpointClass::Ordinary
            };
            endpoints.push(RidgeTopologyEndpoint {
                x: x as f64,
                y: y as f64,
                outward_direction,
                confidence: ridge_confidence[index].max(ridge_coherence[index]),
                class,
            });
        }
    }
    endpoints
}

fn endpoint_course_direction(
    skeleton: &[bool],
    width: usize,
    height: usize,
    start_x: usize,
    start_y: usize,
    max_steps: usize,
) -> Option<f64> {
    let start = start_y * width + start_x;
    let mut previous = start;
    let mut current = neighbor_indexes(width, height, start_x, start_y)
        .into_iter()
        .find(|neighbor| skeleton[*neighbor])?;
    let mut previous_direction = ((current / width) as f64 - start_y as f64)
        .atan2((current % width) as f64 - start_x as f64);
    for _ in 1..max_steps {
        let candidates = neighbor_indexes(width, height, current % width, current / width)
            .into_iter()
            .filter(|neighbor| skeleton[*neighbor] && *neighbor != previous)
            .collect::<Vec<_>>();
        let Some(next) = candidates.into_iter().min_by(|left, right| {
            let direction = |candidate: usize| {
                ((candidate / width) as f64 - (current / width) as f64)
                    .atan2((candidate % width) as f64 - (current % width) as f64)
            };
            directional_angle_error(previous_direction, direction(*left)).total_cmp(
                &directional_angle_error(previous_direction, direction(*right)),
            )
        }) else {
            break;
        };
        previous_direction = ((next / width) as f64 - (current / width) as f64)
            .atan2((next % width) as f64 - (current % width) as f64);
        previous = current;
        current = next;
    }
    Some(
        ((current / width) as f64 - start_y as f64)
            .atan2((current % width) as f64 - start_x as f64),
    )
}

fn hard_ending_events(
    endpoints: &[RidgeTopologyEndpoint],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
    min_event_confidence: f64,
    min_boundary_distance: f64,
) -> Vec<RidgeTopologyEvent> {
    endpoints
        .iter()
        .filter(|endpoint| {
            endpoint.class == RidgeEndpointClass::Ordinary
                && endpoint.confidence >= min_event_confidence
        })
        .filter_map(|endpoint| {
            let x = endpoint.x as usize;
            let y = endpoint.y as usize;
            let boundary_distance =
                topology_boundary_distance(ridge_confidence, width, height, x, y, 10);
            (boundary_distance >= min_boundary_distance).then_some(RidgeTopologyEvent {
                kind: RidgeTopologyKind::Ending,
                x: endpoint.x,
                y: endpoint.y,
                other_x: None,
                other_y: None,
                confidence: endpoint.confidence,
                boundary_distance,
                directions: vec![wrap_angle(endpoint.outward_direction + PI)],
                gap_length: None,
            })
        })
        .collect()
}

pub(in crate::features) fn extract_soft_topology_events(
    endpoints: &[RidgeTopologyEndpoint],
    skeleton: &[bool],
    hard_ridge: &[bool],
    uncertainty: &[bool],
    width: usize,
    height: usize,
) -> Vec<SoftTopologyEvent> {
    let mut censored = endpoints
        .iter()
        .filter(|endpoint| endpoint.class != RidgeEndpointClass::BorderTruncated)
        .collect::<Vec<_>>();
    censored.sort_by(|left, right| right.confidence.total_cmp(&left.confidence));
    censored.truncate(24);
    let mut events = Vec::new();

    for first in 0..censored.len() {
        for second in first + 1..censored.len() {
            let a = censored[first];
            let b = censored[second];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let distance = dx.hypot(dy);
            if !(2.0..=12.0).contains(&distance) {
                continue;
            }
            let direction = dy.atan2(dx);
            let first_error = directional_angle_error(a.outward_direction, direction);
            let second_error =
                directional_angle_error(b.outward_direction, wrap_angle(direction + PI));
            if first_error > 35.0_f64.to_radians() || second_error > 35.0_f64.to_radians() {
                continue;
            }
            let (uncertainty_fraction, valley_fraction) =
                topology_line_evidence(hard_ridge, uncertainty, width, height, a.x, a.y, b.x, b.y);
            if uncertainty_fraction < 0.35 || valley_fraction > 0.35 {
                continue;
            }
            let alignment = 1.0 - (first_error + second_error) / (2.0 * 35.0_f64.to_radians());
            events.push(SoftTopologyEvent {
                kind: SoftTopologyKind::Continuation,
                x: a.x,
                y: a.y,
                other_x: Some(b.x),
                other_y: Some(b.y),
                confidence: a.confidence.min(b.confidence)
                    * uncertainty_fraction
                    * alignment.max(0.0),
                directions: vec![a.outward_direction, b.outward_direction],
                length: distance,
                uncertainty_fraction,
            });
        }
    }

    for endpoint in &censored {
        let mut best: Option<SoftTopologyEvent> = None;
        let min_x = (endpoint.x as usize).saturating_sub(14);
        let max_x = (endpoint.x as usize + 14).min(width - 2);
        let min_y = (endpoint.y as usize).saturating_sub(14);
        let max_y = (endpoint.y as usize + 14).min(height - 2);
        for target_y in min_y.max(1)..=max_y {
            for target_x in min_x.max(1)..=max_x {
                let target = target_y * width + target_x;
                if !skeleton[target]
                    || binary_transition_count(&neighbor_ring_at(
                        skeleton, width, target_x, target_y,
                    )) != 2
                {
                    continue;
                }
                let dx = target_x as f64 - endpoint.x;
                let dy = target_y as f64 - endpoint.y;
                let distance = dx.hypot(dy);
                if !(2.0..=14.0).contains(&distance) {
                    continue;
                }
                let approach_error =
                    directional_angle_error(endpoint.outward_direction, dy.atan2(dx));
                if approach_error > 40.0_f64.to_radians() {
                    continue;
                }
                let (uncertainty_fraction, valley_fraction) = topology_line_evidence(
                    hard_ridge,
                    uncertainty,
                    width,
                    height,
                    endpoint.x,
                    endpoint.y,
                    target_x as f64,
                    target_y as f64,
                );
                if uncertainty_fraction < 0.2 || valley_fraction > 0.45 {
                    continue;
                }
                let mut branches =
                    skeleton_course_branches(skeleton, width, height, target_x, target_y, 18);
                branches.push(SkeletonBranch {
                    direction: (endpoint.y - target_y as f64).atan2(endpoint.x - target_x as f64),
                    length: distance,
                    reaches_edge: false,
                });
                deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
                let Some(directions) = topology_bifurcation_signature(&branches) else {
                    continue;
                };
                let alignment = 1.0 - approach_error / 40.0_f64.to_radians();
                let candidate = SoftTopologyEvent {
                    kind: SoftTopologyKind::Junction,
                    x: target_x as f64,
                    y: target_y as f64,
                    other_x: Some(endpoint.x),
                    other_y: Some(endpoint.y),
                    confidence: endpoint.confidence * uncertainty_fraction * alignment.max(0.0),
                    directions,
                    length: distance,
                    uncertainty_fraction,
                };
                if best
                    .as_ref()
                    .is_none_or(|current| candidate.confidence > current.confidence)
                {
                    best = Some(candidate);
                }
            }
        }
        if let Some(candidate) = best {
            events.push(candidate);
        }
    }

    for first in 0..censored.len() {
        for second in first + 1..censored.len() {
            for third in second + 1..censored.len() {
                let branches = [censored[first], censored[second], censored[third]];
                let center_x = branches.iter().map(|endpoint| endpoint.x).sum::<f64>() / 3.0;
                let center_y = branches.iter().map(|endpoint| endpoint.y).sum::<f64>() / 3.0;
                let mut branch_geometry = Vec::new();
                let mut support_total = 0.0;
                let mut alignment_total = 0.0;
                let mut valid = true;
                for endpoint in branches {
                    let dx = center_x - endpoint.x;
                    let dy = center_y - endpoint.y;
                    let distance = dx.hypot(dy);
                    let alignment_error =
                        directional_angle_error(endpoint.outward_direction, dy.atan2(dx));
                    if !(2.0..=10.0).contains(&distance) || alignment_error > 40.0_f64.to_radians()
                    {
                        valid = false;
                        break;
                    }
                    let (uncertainty_fraction, valley_fraction) = topology_line_evidence(
                        hard_ridge,
                        uncertainty,
                        width,
                        height,
                        endpoint.x,
                        endpoint.y,
                        center_x,
                        center_y,
                    );
                    if uncertainty_fraction < 0.25 || valley_fraction > 0.4 {
                        valid = false;
                        break;
                    }
                    support_total += uncertainty_fraction;
                    alignment_total += 1.0 - alignment_error / 40.0_f64.to_radians();
                    branch_geometry.push(SkeletonBranch {
                        direction: (endpoint.y - center_y).atan2(endpoint.x - center_x),
                        length: distance,
                        reaches_edge: false,
                    });
                }
                if !valid {
                    continue;
                }
                let Some(directions) = topology_bifurcation_signature(&branch_geometry) else {
                    continue;
                };
                let uncertainty_fraction = support_total / 3.0;
                let confidence = branches
                    .iter()
                    .map(|endpoint| endpoint.confidence)
                    .reduce(f64::min)
                    .unwrap_or(0.0)
                    * uncertainty_fraction
                    * (alignment_total / 3.0).max(0.0);
                events.push(SoftTopologyEvent {
                    kind: SoftTopologyKind::Junction,
                    x: center_x,
                    y: center_y,
                    other_x: None,
                    other_y: None,
                    confidence,
                    directions,
                    length: branch_geometry
                        .iter()
                        .map(|branch| branch.length)
                        .sum::<f64>()
                        / 3.0,
                    uncertainty_fraction,
                });
            }
        }
    }
    suppress_nearby_soft_events(events, 4.0)
}

pub(in crate::features) fn skeleton_course_branches(
    skeleton: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    max_steps: usize,
) -> Vec<SkeletonBranch> {
    let start = y * width + x;
    let anchor_x = x as f64;
    let anchor_y = y as f64;
    let mut branches = Vec::new();
    for neighbor in neighbor_indexes(width, height, x, y)
        .into_iter()
        .filter(|neighbor| skeleton[*neighbor])
    {
        let mut previous = start;
        let mut current = neighbor;
        let mut length = pixel_step_length(start, neighbor, width);
        let mut samples = vec![neighbor];
        let mut previous_direction =
            ((current / width) as f64 - y as f64).atan2((current % width) as f64 - x as f64);
        for _ in 1..max_steps {
            let candidates = neighbor_indexes(width, height, current % width, current / width)
                .into_iter()
                .filter(|candidate| {
                    skeleton[*candidate] && *candidate != previous && !samples.contains(candidate)
                })
                .collect::<Vec<_>>();
            let Some(next) = candidates.into_iter().min_by(|left, right| {
                let direction = |candidate: usize| {
                    ((candidate / width) as f64 - (current / width) as f64)
                        .atan2((candidate % width) as f64 - (current % width) as f64)
                };
                directional_angle_error(previous_direction, direction(*left)).total_cmp(
                    &directional_angle_error(previous_direction, direction(*right)),
                )
            }) else {
                break;
            };
            let next_direction = ((next / width) as f64 - (current / width) as f64)
                .atan2((next % width) as f64 - (current % width) as f64);
            if directional_angle_error(previous_direction, next_direction) > 75.0_f64.to_radians() {
                break;
            }
            previous_direction = ((next / width) as f64 - (current / width) as f64)
                .atan2((next % width) as f64 - (current % width) as f64);
            previous = current;
            current = next;
            length += pixel_step_length(previous, current, width);
            samples.push(current);
        }
        let Some(direction) = fit_skeleton_course_direction(anchor_x, anchor_y, &samples, width)
        else {
            continue;
        };
        let current_x = current % width;
        let current_y = current / width;
        branches.push(SkeletonBranch {
            direction,
            length,
            reaches_edge: current_x <= 1
                || current_y <= 1
                || current_x + 2 >= width
                || current_y + 2 >= height,
        });
    }
    branches
}

fn fit_skeleton_course_direction(
    anchor_x: f64,
    anchor_y: f64,
    samples: &[usize],
    width: usize,
) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let fit_start = samples.len().min(2);
    let fit_samples = if samples.len() > fit_start + 2 {
        &samples[fit_start..]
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
    let mut cov_xx = 0.0;
    let mut cov_xy = 0.0;
    let mut cov_yy = 0.0;
    for sample in fit_samples {
        let dx = (*sample % width) as f64 - mean_x;
        let dy = (*sample / width) as f64 - mean_y;
        cov_xx += dx * dx;
        cov_xy += dx * dy;
        cov_yy += dy * dy;
    }
    let mut direction = if cov_xx + cov_yy > 1.0e-6 {
        0.5 * (2.0 * cov_xy).atan2(cov_xx - cov_yy)
    } else {
        let sample = *fit_samples.last()?;
        ((sample / width) as f64 - anchor_y).atan2((sample % width) as f64 - anchor_x)
    };
    let outward_x = mean_x - anchor_x;
    let outward_y = mean_y - anchor_y;
    if direction.cos() * outward_x + direction.sin() * outward_y < 0.0 {
        direction = wrap_angle(direction + PI);
    }
    Some(direction)
}

fn topology_line_evidence(
    hard_ridge: &[bool],
    uncertainty: &[bool],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> (f64, f64) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as usize;
    let mut uncertain_count = 0.0;
    let mut valley_count = 0.0;
    let mut count = 0.0;
    for step in 1..steps {
        let fraction = step as f64 / steps as f64;
        let x = (x0 + (x1 - x0) * fraction)
            .round()
            .clamp(0.0, (width - 1) as f64) as usize;
        let y = (y0 + (y1 - y0) * fraction)
            .round()
            .clamp(0.0, (height - 1) as f64) as usize;
        let index = y * width + x;
        if uncertainty[index] {
            uncertain_count += 1.0;
        } else if !hard_ridge[index] {
            valley_count += 1.0;
        }
        count += 1.0;
    }
    if count == 0.0 {
        (0.0, 1.0)
    } else {
        (uncertain_count / count, valley_count / count)
    }
}

pub(in crate::features) fn soft_junction_events_from_relaxed_candidates(
    relaxed_candidates: &[RidgeTopologyEvent],
    existing_soft: &[SoftTopologyEvent],
    hard_candidates: &[RidgeTopologyEvent],
) -> Vec<SoftTopologyEvent> {
    relaxed_candidates
        .iter()
        .filter(|candidate| candidate.kind == RidgeTopologyKind::Bifurcation)
        .filter(|candidate| candidate.directions.len() >= 3)
        .filter(|candidate| {
            !hard_candidates
                .iter()
                .any(|hard| (hard.x - candidate.x).hypot(hard.y - candidate.y) <= 3.0)
        })
        .filter(|candidate| {
            !existing_soft
                .iter()
                .any(|soft| (soft.x - candidate.x).hypot(soft.y - candidate.y) <= 3.0)
        })
        .map(|candidate| SoftTopologyEvent {
            kind: SoftTopologyKind::BranchAnomaly,
            x: candidate.x,
            y: candidate.y,
            other_x: None,
            other_y: None,
            // Relaxed candidates are plausible anomaly descriptors, not hard
            // topology. Keep their confidence deliberately below events
            // supported by hard-skeleton endpoints.
            confidence: candidate.confidence * 0.35,
            directions: candidate.directions.clone(),
            length: 0.0,
            uncertainty_fraction: 1.0,
        })
        .collect()
}

fn suppress_nearby_soft_events(
    mut events: Vec<SoftTopologyEvent>,
    radius: f64,
) -> Vec<SoftTopologyEvent> {
    events.sort_by(|left, right| right.confidence.total_cmp(&left.confidence));
    let mut retained: Vec<SoftTopologyEvent> = Vec::new();
    for event in events {
        if retained.iter().any(|other| {
            other.kind == event.kind && (other.x - event.x).hypot(other.y - event.y) <= radius
        }) {
            continue;
        }
        retained.push(event);
    }
    retained
}

pub(in crate::features) fn topology_boundary_distance(
    confidence: &[f64],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    max_radius: usize,
) -> f64 {
    let mut best = (x.min(width - 1 - x).min(y).min(height - 1 - y) + 1) as f64;
    for sample_y in y.saturating_sub(max_radius)..=(y + max_radius).min(height - 1) {
        for sample_x in x.saturating_sub(max_radius)..=(x + max_radius).min(width - 1) {
            if confidence[sample_y * width + sample_x] >= 0.25 {
                continue;
            }
            best = best.min(
                ((sample_x as f64 - x as f64).powi(2) + (sample_y as f64 - y as f64).powi(2))
                    .sqrt(),
            );
        }
    }
    best.min(max_radius as f64 + 1.0)
}

pub(in crate::features) fn topology_contact_support(
    confidence: &[f64],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    radius: usize,
) -> f64 {
    let mut total = 0.0;
    let mut samples = 0;
    for sample_y in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
        for sample_x in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
            let distance = (sample_x as f64 - x as f64).hypot(sample_y as f64 - y as f64);
            if distance > radius as f64 {
                continue;
            }
            total += confidence[sample_y * width + sample_x];
            samples += 1;
        }
    }
    if samples == 0 {
        0.0
    } else {
        total / samples as f64
    }
}

fn suppress_nearby_topology_events(
    mut events: Vec<RidgeTopologyEvent>,
    radius: f64,
) -> Vec<RidgeTopologyEvent> {
    events.sort_by(|left, right| {
        right
            .boundary_distance
            .total_cmp(&left.boundary_distance)
            .then_with(|| right.confidence.total_cmp(&left.confidence))
    });
    let mut retained: Vec<RidgeTopologyEvent> = Vec::new();
    for event in events {
        if retained.iter().any(|other| {
            other.kind == event.kind && (other.x - event.x).hypot(other.y - event.y) <= radius
        }) {
            continue;
        }
        retained.push(event);
    }
    retained
}
