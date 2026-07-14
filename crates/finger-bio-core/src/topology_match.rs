//! Shared topology support scoring and descriptor-only edge promotion.
//!
//! This module deliberately works from neutral patch evidence instead of the
//! CLI's real-frame or simulated-mosaic structs.  That keeps frame-stitch,
//! mosaic-sim, mosaic-batch, and mosaic-benchmark on the same topology
//! matching implementation.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod anchors;
mod direction;
mod endpoints;
mod hard_support;
mod promotion;
mod soft_support;
mod types;

pub use anchors::*;
pub use direction::*;
pub use endpoints::*;
pub use hard_support::*;
pub use promotion::*;
pub use soft_support::*;
pub use types::*;

use crate::{Feature, FeatureMatch, SimilarityTransform, spectral_distance};

#[must_use]
pub fn topology_hypothesis_stats(
    patches: &[TopologyPatchEvidence<'_>],
    anchors_by_patch: &[Vec<TopologyAnchorDescriptor>],
    first: usize,
    second: usize,
    transform: SimilarityTransform,
    config: TopologyPromotionConfig,
) -> TopologyHypothesisStats {
    let event_support = topology_transform_support(
        patches[first].topology_events,
        patches[second].topology_events,
        transform,
        config.hard_max_position_error,
    );
    let endpoint_support = endpoint_topology_transform_support(
        patches[first].topology_endpoints,
        patches[second].topology_endpoints,
        transform,
        config.endpoint_max_position_error,
        config.endpoint_max_direction_error,
    );
    let anchor_support = topology_anchor_transform_support(
        &anchors_by_patch[first],
        &anchors_by_patch[second],
        transform,
        config.anchor_max_position_error,
        config.anchor_max_direction_error,
        config.anchor_max_descriptor_distance,
    );
    let soft_hard_support = soft_hard_bifurcation_transform_support(
        patches[first].topology_soft,
        patches[first].topology_events,
        patches[second].topology_soft,
        patches[second].topology_events,
        transform,
        config.hard_max_position_error,
    );
    let topology_support = event_support.ending
        + event_support.bifurcation
        + event_support.gap
        + endpoint_support.ordinary_support;
    let topology_weighted_support = topology_weighted_support(
        event_support.ending,
        event_support.bifurcation,
        event_support.gap,
        endpoint_support.ordinary_support,
    );
    let topology_combined_weighted_support = topology_combined_weighted_support(
        topology_weighted_support,
        anchor_support.weighted_support,
        soft_hard_support.weighted_support,
        config,
    );
    TopologyHypothesisStats {
        topology_support,
        topology_weighted_support,
        topology_combined_weighted_support,
        ending_support: event_support.ending,
        bifurcation_support: event_support.bifurcation,
        gap_support: event_support.gap,
        ordinary_endpoint_support: endpoint_support.ordinary_support,
        border_endpoint_matches: endpoint_support.border_matches,
        uncertain_endpoint_matches: endpoint_support.uncertain_matches,
        mean_topology_error: event_support.mean_position_error,
        mean_endpoint_position_error: endpoint_support.mean_position_error,
        mean_endpoint_direction_error_degrees: endpoint_support.mean_direction_error_degrees,
        anchor_descriptor_matches: anchor_support.matches.len(),
        anchor_descriptor_weighted_support: anchor_support.weighted_support,
        mean_anchor_descriptor_position_error: anchor_support.mean_position_error,
        mean_anchor_descriptor_direction_error_degrees: anchor_support.mean_direction_error_degrees,
        mean_anchor_descriptor_distance_degrees: anchor_support.mean_descriptor_distance_degrees,
        soft_hard_bifurcation_support: soft_hard_support.bifurcation_support,
        soft_hard_weighted_support: soft_hard_support.weighted_support,
        mean_soft_hard_position_error: soft_hard_support.mean_position_error,
        mean_soft_hard_direction_error_degrees: soft_hard_support.mean_direction_error_degrees,
    }
}

#[must_use]
pub fn average_hamming_distance(
    first: &[Feature],
    second: &[Feature],
    inliers: &[FeatureMatch],
) -> f64 {
    if inliers.is_empty() {
        return 9_999.0;
    }
    inliers
        .iter()
        .map(|candidate| {
            first[candidate.a]
                .descriptor
                .hamming_distance(&second[candidate.b].descriptor) as f64
        })
        .sum::<f64>()
        / inliers.len() as f64
}

#[must_use]
pub fn average_spectral_distance(
    first: &[Feature],
    second: &[Feature],
    inliers: &[FeatureMatch],
) -> f64 {
    if inliers.is_empty() {
        return 9_999.0;
    }
    inliers
        .iter()
        .map(|candidate| {
            spectral_distance(&first[candidate.a].spectral, &second[candidate.b].spectral)
        })
        .sum::<f64>()
        / inliers.len() as f64
}
