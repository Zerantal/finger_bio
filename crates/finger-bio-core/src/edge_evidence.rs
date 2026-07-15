//! Transparent, diagnostic-only fusion of pairwise edge evidence.
//!
//! The current weights are deliberately heuristic.  They provide a stable,
//! inspectable common language for diagnostics; they are not calibrated
//! probabilities and must not be used as an acceptance gate without an
//! evaluation/calibration pass.

use crate::MosaicEdge;

/// Evidence outside descriptor matching that may support a pairwise edge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeEvidenceContext {
    /// Hard-topology and soft-topology support for the estimated transform,
    /// excluding topology-anchor descriptor support.
    pub topology_support: f64,
    /// Support from descriptors anchored to topology features.
    pub topology_anchor_support: f64,
    /// Support from anchor-relative contact-blob constellations.
    pub contact_blob_support: f64,
    /// Whether an independently accepted graph cycle confirms the transform.
    pub cycle_confirmed: bool,
}

/// Normalized evidence available for one pairwise placement hypothesis.
///
/// Each quality/support value is in `[0, 1]`. `ambiguity_penalty` is also in
/// `[0, 1]`, where `1` means the descriptor hypothesis is least distinctive.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeEvidenceVector {
    pub inlier_quality: f64,
    pub hamming_quality: f64,
    pub residual_quality: f64,
    pub geometry_quality: f64,
    pub neighbor_quality: f64,
    pub transform_quality: f64,
    pub topology_support: f64,
    pub topology_anchor_support: f64,
    pub contact_blob_support: f64,
    pub cycle_support: f64,
    pub ambiguity_penalty: f64,
}

/// Named log-odds contributions for an [`EdgeEvidenceVector`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeEvidenceScore {
    pub bias: f64,
    pub inliers: f64,
    pub hamming: f64,
    pub residual: f64,
    pub geometry: f64,
    pub neighbor: f64,
    pub transform: f64,
    pub topology: f64,
    pub topology_anchor: f64,
    pub contact_blob: f64,
    pub cycle: f64,
    pub ambiguity: f64,
    pub log_odds: f64,
    /// Heuristic score mapped through a logistic curve. It is intentionally
    /// not a calibrated probability yet.
    pub heuristic_probability: f64,
}

impl EdgeEvidenceVector {
    /// Build a normalized vector from the existing pairwise measurement and
    /// transform-relative supporting evidence.
    #[must_use]
    pub fn from_edge(edge: &MosaicEdge, context: EdgeEvidenceContext) -> Self {
        let inliers = u8::try_from(edge.inliers.min(6)).unwrap_or(6);
        let inlier_quality = f64::from(inliers) / 6.0;
        let hamming_quality = inverse_ratio(edge.average_hamming, 40.0);
        let residual_quality = inverse_ratio(edge.residual_rms, 4.5);
        let geometry_quality = ratio(edge.geometry_score, 100.0);
        let neighbor_quality = unit(edge.neighbor_consistency);
        let transform_quality = inverse_ratio(
            (edge.orientation_rms_degrees / 4.0).max(edge.pair_distance_rms / 1.4),
            1.0,
        );

        // The normalizers intentionally correspond to evidence levels that
        // have been useful in existing promotion diagnostics, rather than to
        // an implicit claim that every evidence family is equally reliable.
        let topology_support = ratio(context.topology_support, 6.0);
        let topology_anchor_support = ratio(context.topology_anchor_support, 2.0);
        let contact_blob_support = ratio(context.contact_blob_support, 2.0);
        let cycle_support = f64::from(context.cycle_confirmed || edge.cycle_confirmed);

        // An inlier margin distinguishes the winning transform from the next
        // descriptor hypothesis. A larger margin reduces this penalty.
        let inlier_margin = u8::try_from(edge.inlier_margin.min(3)).unwrap_or(3);
        let ambiguity_penalty = 1.0 - f64::from(inlier_margin) / 3.0;

        Self {
            inlier_quality,
            hamming_quality,
            residual_quality,
            geometry_quality,
            neighbor_quality,
            transform_quality,
            topology_support,
            topology_anchor_support,
            contact_blob_support,
            cycle_support,
            ambiguity_penalty,
        }
    }

    /// Produce transparent heuristic log-odds contributions.
    #[must_use]
    pub fn score(self) -> EdgeEvidenceScore {
        let bias = -6.0;
        let inliers = 3.2 * self.inlier_quality;
        let hamming = 0.7 * self.hamming_quality;
        let residual = 0.8 * self.residual_quality;
        let geometry = 1.3 * self.geometry_quality;
        let neighbor = 0.75 * self.neighbor_quality;
        let transform = 0.8 * self.transform_quality;
        let topology = 1.5 * self.topology_support;
        let topology_anchor = 1.5 * self.topology_anchor_support;
        let contact_blob = 0.8 * self.contact_blob_support;
        let cycle = 1.0 * self.cycle_support;
        let ambiguity = -2.0 * self.ambiguity_penalty;
        let log_odds = bias
            + inliers
            + hamming
            + residual
            + geometry
            + neighbor
            + transform
            + topology
            + topology_anchor
            + contact_blob
            + cycle
            + ambiguity;
        let heuristic_probability = logistic(log_odds);
        EdgeEvidenceScore {
            bias,
            inliers,
            hamming,
            residual,
            geometry,
            neighbor,
            transform,
            topology,
            topology_anchor,
            contact_blob,
            cycle,
            ambiguity,
            log_odds,
            heuristic_probability,
        }
    }
}

fn unit(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn ratio(value: f64, scale: f64) -> f64 {
    unit(value / scale)
}

fn inverse_ratio(value: f64, scale: f64) -> f64 {
    1.0 - ratio(value, scale)
}

fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponent = value.exp();
        exponent / (1.0 + exponent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EdgeEvidenceKind, SimilarityTransform};

    fn edge() -> MosaicEdge {
        MosaicEdge {
            a: 0,
            b: 1,
            transform_ab: SimilarityTransform::IDENTITY,
            inliers: 6,
            distinct_hypotheses: 2,
            second_best_inliers: 1,
            inlier_margin: 5,
            hypothesis_score_margin: 1.0,
            orientation_rms_degrees: 1.0,
            pair_distance_rms: 0.2,
            average_hamming: 8.0,
            average_spectral: 0.0,
            residual_rms: 0.5,
            inlier_spread: 12.0,
            overlap_ratio: 0.5,
            overlap_ncc: 0.0,
            overlap_correlation: 0.0,
            overlap_pixels: 0,
            neighbor_consistency: 0.9,
            neighbor_hits: 5,
            neighbor_total: 6,
            geometry_score: 90.0,
            score: 0.0,
            evidence_kind: EdgeEvidenceKind::DescriptorOnly,
            descriptor_geometry_accepted: true,
            descriptor_corroboration_candidate: true,
            base_accepted: false,
            accepted: false,
            relaxed_accepted: false,
            topology_anchor_confirmed: false,
            provisional: false,
            cycle_confirmed: false,
            expanded: false,
            promotion_support: 0,
        }
    }

    #[test]
    fn stronger_evidence_increases_the_heuristic_score() {
        let weak = EdgeEvidenceVector::from_edge(&edge(), EdgeEvidenceContext::default()).score();
        let strong = EdgeEvidenceVector::from_edge(
            &edge(),
            EdgeEvidenceContext {
                topology_support: 6.0,
                topology_anchor_support: 2.0,
                contact_blob_support: 2.0,
                cycle_confirmed: true,
            },
        )
        .score();
        assert!(strong.heuristic_probability > weak.heuristic_probability);
        assert!(strong.topology > 0.0);
    }
}
