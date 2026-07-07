//! Rotation-aware keypoint and local descriptor extraction.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::f64::consts::PI;

mod descriptors;
mod keypoints;
mod ridge_evidence;
#[cfg(test)]
mod ridge_tracing;
mod skeleton;
mod structural_patch;
mod topology;
mod topology_junctions;
mod types;

use descriptors::*;
use keypoints::*;
use ridge_evidence::*;
#[cfg(test)]
use ridge_tracing::*;
use skeleton::*;
use topology::*;
#[cfg(test)]
use topology_junctions::*;
pub use types::{
    BinaryDescriptor, DescriptorMode, Feature, FeatureConfig, FeatureError, FeatureExtraction,
    ForegroundConfig, RidgeEndpointClass, RidgeTopologyEndpoint, RidgeTopologyEvent,
    RidgeTopologyKind, SoftTopologyEvent, SoftTopologyKind, TopologyExtraction,
    TopologyJunctionRejection, TopologyJunctionRejectionReason, TopologyPolarity,
};

use crate::GrayImage;
use crate::preprocess::{
    apply_confidence, foreground_confidence, gabor_bank_default, invert, local_standardize_default,
    orientation_and_coherence_default, ridge_foreground_confidence,
};

const PATCH_RADIUS: isize = 8;
const PATCH_SIDE: usize = 17;
const DESCRIPTOR_BITS: usize = 256;
const SPECTRAL_COEFFICIENTS: usize = 5;

/// Extract keypoints and rotation-aware local descriptors.
///
/// # Errors
///
/// Returns [`FeatureError`] when configuration values are invalid or Gabor
/// preprocessing fails.
pub fn extract_features(
    image: &GrayImage,
    config: FeatureConfig,
) -> Result<FeatureExtraction, FeatureError> {
    validate_config(image, config)?;
    let eligibility_confidence = if config.foreground.enabled {
        foreground_confidence(
            image,
            config.foreground.radius,
            config.foreground.low_stddev,
            config.foreground.high_stddev,
            config.foreground.smooth_radius,
        )
    } else {
        foreground_confidence(image, 0, -1.0, 0.0, 0)
    };
    let topology_confidence = if config.foreground.enabled {
        ridge_foreground_confidence(
            image,
            config.foreground.radius,
            config.foreground.low_stddev,
            config.foreground.high_stddev,
            config.foreground.smooth_radius,
            config.foreground.erosion_radius,
        )
    } else {
        eligibility_confidence.clone()
    };
    let confidence = if config.foreground.enabled && config.foreground.ridge_filter {
        topology_confidence.clone()
    } else {
        eligibility_confidence.clone()
    };
    let foreground = confidence.unit_image();
    let foreground_coverage =
        confidence.values().iter().sum::<f64>() / confidence.values().len() as f64;
    let normalized_source = local_standardize_default(image);
    let normalized = apply_confidence(&normalized_source, &confidence);
    let gabor = gabor_bank_default(image)?;
    let orientation = orientation_and_coherence_default(&normalized_source);
    let inverted_topology_gabor;
    let topology_gabor = match config.topology_polarity {
        TopologyPolarity::DarkLines => &gabor,
        TopologyPolarity::BrightLines => {
            inverted_topology_gabor = invert(&gabor);
            &inverted_topology_gabor
        }
    };
    let topology_orientation = orientation_and_coherence_default(topology_gabor);
    let topology = extract_ridge_topology_with_orientation(
        topology_gabor,
        topology_confidence.values(),
        eligibility_confidence.values(),
        topology_orientation.orientations(),
        topology_orientation.coherence(),
    );
    let gabor_masked = apply_confidence(&gabor, &confidence);
    let response = sobel_magnitude(&gabor);
    let candidates = nonmax_keypoints(
        image.width(),
        image.height(),
        &response,
        orientation.coherence(),
        eligibility_confidence.values(),
        config,
    );

    let mut features = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let index = candidate.y * image.width() + candidate.x;
        let angle = orientation.orientations()[index];
        let (descriptor, patch_stddev) = canonical_descriptor(
            &gabor,
            candidate.x,
            candidate.y,
            angle,
            config.descriptor_mode,
        );
        let spectral_patch = sample_oriented_patch(&gabor, candidate.x, candidate.y, angle);
        features.push(Feature {
            x: candidate.x,
            y: candidate.y,
            angle,
            response: candidate.score,
            coherence: orientation.coherence()[index],
            descriptor,
            patch_stddev,
            spectral: spectral_descriptor_from_patch(&spectral_patch),
        });
    }

    if config.descriptor_mode == DescriptorMode::Context {
        append_context_descriptors(&mut features);
    }

    Ok(FeatureExtraction {
        features,
        normalized,
        gabor,
        gabor_masked,
        foreground,
        foreground_coverage,
        response,
        topology_binary: topology.binary,
        topology_uncertainty: topology.uncertainty,
        topology_skeleton: topology.skeleton,
        topology_junction_candidates: topology.junction_candidates,
        topology_junction_rejections: topology.junction_rejections,
        topology_trace_mask: topology.trace_mask,
        topology_trace_junction_candidates: topology.trace_junction_candidates,
        topology_endpoints: topology.endpoints,
        topology_soft: topology.soft_topology,
        topology: topology.topology,
        topology_orientation: topology_orientation.orientations().to_vec(),
        topology_coherence: topology_orientation.coherence().to_vec(),
    })
}

fn validate_config(image: &GrayImage, config: FeatureConfig) -> Result<(), FeatureError> {
    if config.max_features == 0 {
        return Err(FeatureError::InvalidConfig("max_features must be positive"));
    }
    if !config.min_response_percentile.is_finite()
        || !(0.0..=100.0).contains(&config.min_response_percentile)
    {
        return Err(FeatureError::InvalidConfig(
            "min_response_percentile must be between 0 and 100",
        ));
    }
    if !config.min_coherence.is_finite() || !(0.0..=1.0).contains(&config.min_coherence) {
        return Err(FeatureError::InvalidConfig(
            "min_coherence must be between 0 and 1",
        ));
    }
    if config.border * 2 >= image.width() || config.border * 2 >= image.height() {
        return Err(FeatureError::InvalidConfig(
            "border must leave a non-empty image interior",
        ));
    }
    if config.nonmax_radius == 0 {
        return Err(FeatureError::InvalidConfig(
            "nonmax_radius must be positive",
        ));
    }
    let foreground = config.foreground;
    if !foreground.low_stddev.is_finite()
        || !foreground.high_stddev.is_finite()
        || foreground.high_stddev <= foreground.low_stddev
        || !foreground.min_center_confidence.is_finite()
        || !(0.0..=1.0).contains(&foreground.min_center_confidence)
        || !foreground.min_descriptor_support.is_finite()
        || !(0.0..=1.0).contains(&foreground.min_descriptor_support)
    {
        return Err(FeatureError::InvalidConfig(
            "foreground thresholds must be finite, ordered, and within valid confidence ranges",
        ));
    }
    Ok(())
}

fn boolean_image(width: usize, height: usize, mask: &[bool]) -> GrayImage {
    GrayImage::new(
        crate::ImageDimensions { width, height },
        mask.iter()
            .map(|value| if *value { 255 } else { 0 })
            .collect(),
    )
    .expect("boolean mask dimensions should match the image")
}

fn wrap_angle(angle: f64) -> f64 {
    angle.rem_euclid(2.0 * PI)
}

fn directional_angle_error(first: f64, second: f64) -> f64 {
    let delta = (wrap_angle(first) - wrap_angle(second)).abs();
    delta.min(2.0 * PI - delta)
}

fn axial_angle_delta(first: f64, second: f64) -> f64 {
    let mut delta = angle_diff(first, second).abs();
    if delta > PI / 2.0 {
        delta = PI - delta;
    }
    delta
}

fn angle_diff(first: f64, second: f64) -> f64 {
    (first - second + PI).rem_euclid(2.0 * PI) - PI
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageDimensions;

    fn procedural_image() -> GrayImage {
        let dimensions = ImageDimensions {
            width: 64,
            height: 80,
        };
        let pixels = (0..dimensions.height)
            .flat_map(|y| {
                (0..dimensions.width)
                    .map(move |x| ((x * 31 + y * 17 + x * y * 3 + (x * x + y * y) * 5) % 256) as u8)
            })
            .collect();
        GrayImage::new(dimensions, pixels).unwrap()
    }

    #[test]
    fn binary_descriptor_matches_python_nibble_order() {
        let descriptor =
            BinaryDescriptor::from_bits(&[true, false, true, false, false, true, true, true, true]);
        assert_eq!(descriptor.to_hex(), "a78");
        assert_eq!(descriptor.count_ones(), 6);
        assert_eq!(descriptor.bit_len(), 9);
    }

    #[test]
    fn extracts_deterministic_features_for_all_modes() {
        for descriptor_mode in [
            DescriptorMode::Random,
            DescriptorMode::Context,
            DescriptorMode::Hybrid,
            DescriptorMode::Profile,
            DescriptorMode::Structural,
        ] {
            let extraction = extract_features(
                &procedural_image(),
                FeatureConfig {
                    max_features: 64,
                    descriptor_mode,
                    ..FeatureConfig::default()
                },
            )
            .unwrap();
            assert!(!extraction.features.is_empty());
            let expected_bits = if descriptor_mode == DescriptorMode::Context {
                336
            } else {
                256
            };
            assert!(
                extraction
                    .features
                    .iter()
                    .all(|feature| feature.descriptor.bit_len() == expected_bits
                        && feature.spectral.len() == 24)
            );
        }
    }

    #[test]
    fn matches_python_reference_keypoints_and_random_descriptors() {
        let extraction = extract_features(
            &procedural_image(),
            FeatureConfig {
                max_features: 64,
                ..FeatureConfig::default()
            },
        )
        .unwrap();
        let locations: Vec<_> = extraction
            .features
            .iter()
            .map(|feature| (feature.x, feature.y))
            .collect();
        assert_eq!(
            locations,
            [
                (17, 16),
                (14, 19),
                (26, 69),
                (47, 13),
                (10, 46),
                (42, 40),
                (38, 44),
                (35, 33),
                (31, 37),
                (11, 69),
            ]
        );
        assert_eq!(
            extraction.features[0].descriptor.to_hex(),
            "3e0a3e3b24851ad5a8b6bf23221130a56be759f50cca40ef7e91b1cf47219461"
        );
        assert_eq!(
            extraction.features[9].descriptor.to_hex(),
            "3d4d4e30209c8f08e124b13a87c8b679edae1df65e9942987d2d918e57a8bb09"
        );
    }

    #[test]
    fn rejects_invalid_feature_configuration() {
        let result = extract_features(
            &procedural_image(),
            FeatureConfig {
                max_features: 0,
                ..FeatureConfig::default()
            },
        );
        assert_eq!(
            result,
            Err(FeatureError::InvalidConfig("max_features must be positive"))
        );
    }

    #[test]
    fn skeleton_sector_counts_detect_endings_and_bifurcation() {
        let mut skeleton = vec![false; PATCH_SIDE * PATCH_SIDE];
        let center = PATCH_RADIUS as usize;
        for x in center..=center + 2 {
            skeleton[center * PATCH_SIDE + x] = true;
        }
        for y in center - 2..=center {
            skeleton[y * PATCH_SIDE + center] = true;
        }
        for offset in 0..=2 {
            skeleton[(center + offset) * PATCH_SIDE + (center - offset)] = true;
        }

        let (endings, bifurcations) = skeleton_minutiae_sectors(&skeleton);
        let ending_total = endings.iter().sum::<f64>();
        let bifurcation_total = bifurcations.iter().sum::<f64>();

        assert!((ending_total - 1.0).abs() < 1.0e-9);
        assert!((bifurcation_total - 1.0).abs() < 1.0e-9);
        assert!(endings.iter().filter(|value| **value > 0.0).count() >= 3);
        assert_eq!(bifurcations.iter().filter(|value| **value > 0.0).count(), 1);
    }

    #[test]
    fn skeleton_course_branches_fit_sustained_course_past_local_kink() {
        let width = 32;
        let height = 32;
        let mut skeleton = vec![false; width * height];
        let anchor_x = 12;
        let anchor_y = 12;
        skeleton[anchor_y * width + anchor_x] = true;

        // This branch starts vertically, then quickly settles into a
        // rightward ridge course. Short local bearings report "down"; the
        // fitted course should report the sustained horizontal direction.
        for (x, y) in [
            (12, 13),
            (12, 14),
            (13, 15),
            (14, 15),
            (15, 15),
            (16, 15),
            (17, 15),
            (18, 15),
            (19, 15),
            (20, 15),
        ] {
            skeleton[y * width + x] = true;
        }
        for x in 5..=11 {
            skeleton[anchor_y * width + x] = true;
        }

        let branches = skeleton_course_branches(&skeleton, width, height, anchor_x, anchor_y, 18);
        let fitted = branches
            .iter()
            .find(|branch| directional_angle_error(branch.direction, 0.0) < PI / 4.0)
            .expect("rightward fitted branch");

        assert!(fitted.length >= 8.0);
        assert!(directional_angle_error(fitted.direction, 0.0) < 15.0_f64.to_radians());
    }

    #[test]
    fn short_terminal_branch_pruning_preserves_main_bifurcation_courses() {
        let width = 21;
        let height = 21;
        let mut skeleton = vec![false; width * height];
        for y in 4..=16 {
            skeleton[y * width + 10] = true;
        }
        for x in 10..=16 {
            skeleton[10 * width + x] = true;
        }
        for x in 7..=9 {
            skeleton[10 * width + x] = true;
        }

        prune_short_terminal_skeleton_branches(&mut skeleton, width, height, 5.0);

        assert!(skeleton[4 * width + 10]);
        assert!(skeleton[16 * width + 10]);
        assert!(skeleton[10 * width + 16]);
        assert!(!skeleton[10 * width + 7]);
        assert!(skeleton[10 * width + 10]);
    }

    #[test]
    fn full_frame_topology_does_not_invent_hard_gap_connections() {
        let width = 33;
        let height = 33;
        let mut pixels = vec![220; width * height];
        for x in 5..=13 {
            pixels[24 * width + x] = 20;
        }
        for x in 19..=27 {
            pixels[24 * width + x] = 20;
        }
        for y in 7..=17 {
            pixels[y * width + 16] = 20;
        }
        for offset in 0..=8 {
            pixels[(17 + offset) * width + 16 - offset] = 20;
            pixels[(17 + offset) * width + 16 + offset] = 20;
        }
        let image = GrayImage::new(crate::ImageDimensions { width, height }, pixels).unwrap();
        let events = extract_ridge_topology(&image, &vec![1.0; width * height]).topology;

        assert!(
            events
                .iter()
                .all(|event| event.kind != RidgeTopologyKind::Gap)
        );
        assert!(events.iter().any(|event| {
            event.kind == RidgeTopologyKind::Ending
                && (22.0..=26.0).contains(&event.y)
                && event.x <= 15.0
        }));
        assert!(events.iter().any(|event| {
            event.kind == RidgeTopologyKind::Ending
                && (22.0..=26.0).contains(&event.y)
                && event.x >= 17.0
        }));
    }

    #[test]
    fn full_frame_topology_rejects_low_confidence_boundary_events() {
        let width = 25;
        let height = 25;
        let mut pixels = vec![220; width * height];
        for x in 2..=12 {
            pixels[12 * width + x] = 20;
        }
        for y in 8..=16 {
            pixels[y * width + 2] = 20;
        }
        let mut confidence = vec![1.0; width * height];
        for y in 0..height {
            for x in 0..=4 {
                confidence[y * width + x] = 0.0;
            }
        }
        let image = GrayImage::new(crate::ImageDimensions { width, height }, pixels).unwrap();
        let events = extract_ridge_topology(&image, &confidence).topology;

        assert!(events.iter().all(|event| event.x > 4.0));
    }

    #[test]
    fn hard_bifurcations_require_contact_interior_support() {
        fn y_junction(width: usize, height: usize, center_x: usize, center_y: usize) -> Vec<bool> {
            let mut skeleton = vec![false; width * height];
            for step in 0..=7 {
                skeleton[(center_y + step) * width + center_x] = true;
                skeleton[(center_y - step) * width + center_x.saturating_sub(step)] = true;
                skeleton[(center_y - step) * width + center_x + step] = true;
            }
            skeleton
        }

        let width = 25;
        let height = 25;
        let mut confidence = vec![1.0; width * height];
        for y in 0..height {
            for x in 0..=3 {
                confidence[y * width + x] = 0.0;
            }
        }

        let interior = y_junction(width, height, 14, 12);
        let (interior_events, interior_rejections) = topology_bifurcation_analysis(
            &interior,
            &confidence,
            &confidence,
            width,
            height,
            false,
        );
        assert_eq!(interior_events.len(), 1);
        assert!(interior_rejections.iter().all(|rejection| {
            rejection.reason != TopologyJunctionRejectionReason::NearBoundary
        }));

        let peripheral = y_junction(width, height, 8, 12);
        let (peripheral_events, peripheral_rejections) = topology_bifurcation_analysis(
            &peripheral,
            &confidence,
            &confidence,
            width,
            height,
            false,
        );
        assert!(peripheral_events.is_empty());
        assert!(peripheral_rejections.iter().any(|rejection| {
            rejection.reason == TopologyJunctionRejectionReason::NearBoundary
        }));
    }

    #[test]
    fn hard_bifurcation_contact_gate_uses_contact_not_ridge_center_confidence() {
        let width = 25;
        let height = 25;
        let mut skeleton = vec![false; width * height];
        let center_x = 12;
        let center_y = 12;
        for step in 0..=7 {
            skeleton[(center_y + step) * width + center_x] = true;
            skeleton[(center_y - step) * width + center_x.saturating_sub(step)] = true;
            skeleton[(center_y - step) * width + center_x + step] = true;
        }
        let mut ridge_confidence = vec![1.0; width * height];
        ridge_confidence[center_y * width + center_x] = 0.0;
        let contact_confidence = vec![1.0; width * height];

        let (events, rejections) = topology_bifurcation_analysis(
            &skeleton,
            &ridge_confidence,
            &contact_confidence,
            width,
            height,
            false,
        );

        assert_eq!(events.len(), 1);
        assert!(rejections.iter().all(|rejection| {
            rejection.reason != TopologyJunctionRejectionReason::NearBoundary
        }));
    }

    #[test]
    fn bifurcation_signature_accepts_symmetric_and_asymmetric_splits() {
        let y_shape = [
            SkeletonBranch {
                direction: -90.0_f64.to_radians(),
                length: 8.0,
                reaches_edge: false,
                fit_residual: 0.0,
            },
            SkeletonBranch {
                direction: 135.0_f64.to_radians(),
                length: 6.0,
                reaches_edge: false,
                fit_residual: 0.0,
            },
            SkeletonBranch {
                direction: 45.0_f64.to_radians(),
                length: 6.0,
                reaches_edge: false,
                fit_residual: 0.0,
            },
        ];
        let asymmetric_split = [
            SkeletonBranch {
                direction: 180.0_f64.to_radians(),
                length: 8.0,
                reaches_edge: false,
                fit_residual: 0.0,
            },
            SkeletonBranch {
                direction: 0.0_f64.to_radians(),
                length: 8.0,
                reaches_edge: false,
                fit_residual: 0.0,
            },
            SkeletonBranch {
                direction: -45.0_f64.to_radians(),
                length: 6.0,
                reaches_edge: false,
                fit_residual: 0.0,
            },
        ];

        assert!(topology_bifurcation_signature(&y_shape).is_some());
        assert!(topology_bifurcation_signature(&asymmetric_split).is_some());
    }

    #[test]
    fn ridge_bridging_connects_short_aligned_gap() {
        let width = 21;
        let height = 21;
        let mut binary = vec![false; width * height];
        for x in 4..=8 {
            binary[10 * width + x] = true;
        }
        for x in 12..=16 {
            binary[10 * width + x] = true;
        }
        let confidence = vec![1.0; width * height];
        bridge_ridge_gaps(&mut binary, &confidence, width, height);

        assert!(binary[10 * width + 10]);
    }

    #[test]
    fn ridge_tracer_preserves_short_faint_gap_as_uncertain() {
        let width = 25;
        let height = 25;
        let mut pixels = vec![180; width * height];
        for x in 4..=20 {
            pixels[12 * width + x] = if (10..=14).contains(&x) { 120 } else { 70 };
        }
        let image = GrayImage::new(crate::ImageDimensions { width, height }, pixels).unwrap();
        let orientation = vec![0.0; width * height];
        let coherence = vec![1.0; width * height];
        let confidence = vec![1.0; width * height];
        let evidence = gabor_ridge_evidence(&image, Some(&coherence));
        let trace = trace_ridges(
            &image,
            &confidence,
            &orientation,
            &coherence,
            &evidence.hard_ridge,
            evidence.hard_ridge_threshold,
        );

        assert!(!trace[12 * width + 12]);
        assert!(trace[12 * width + 16]);
    }

    #[test]
    fn relaxed_bifurcation_candidate_becomes_branch_anomaly() {
        let candidate = RidgeTopologyEvent {
            kind: RidgeTopologyKind::Bifurcation,
            x: 10.0,
            y: 12.0,
            other_x: None,
            other_y: None,
            confidence: 0.8,
            boundary_distance: 8.0,
            directions: vec![PI, 0.0, -45.0_f64.to_radians()],
            gap_length: None,
        };

        let soft = soft_junction_events_from_relaxed_candidates(&[candidate.clone()], &[], &[]);

        assert_eq!(soft.len(), 1);
        assert_eq!(soft[0].kind, SoftTopologyKind::BranchAnomaly);
        assert_eq!(soft[0].directions.len(), 3);
        assert!(soft[0].confidence < candidate.confidence);

        let suppressed =
            soft_junction_events_from_relaxed_candidates(&[candidate.clone()], &[], &[candidate]);
        assert!(suppressed.is_empty());
    }

    #[test]
    fn soft_continuation_requires_uncertainty_instead_of_a_clear_valley() {
        let width = 17;
        let height = 17;
        let endpoints = vec![
            RidgeTopologyEndpoint {
                x: 4.0,
                y: 8.0,
                outward_direction: 0.0,
                confidence: 1.0,
                class: RidgeEndpointClass::UncertaintyTruncated,
            },
            RidgeTopologyEndpoint {
                x: 12.0,
                y: 8.0,
                outward_direction: PI,
                confidence: 1.0,
                class: RidgeEndpointClass::UncertaintyTruncated,
            },
        ];
        let skeleton = vec![false; width * height];
        let hard_ridge = vec![false; width * height];
        let mut uncertainty = vec![false; width * height];
        for x in 5..12 {
            uncertainty[8 * width + x] = true;
        }

        let supported = extract_soft_topology_events(
            &endpoints,
            &skeleton,
            &hard_ridge,
            &uncertainty,
            width,
            height,
        );
        assert!(
            supported
                .iter()
                .any(|event| event.kind == SoftTopologyKind::Continuation)
        );

        let clear_valley = vec![false; width * height];
        let rejected = extract_soft_topology_events(
            &endpoints,
            &skeleton,
            &hard_ridge,
            &clear_valley,
            width,
            height,
        );
        assert!(
            rejected
                .iter()
                .all(|event| event.kind != SoftTopologyKind::Continuation)
        );
    }

    #[test]
    fn ordinary_endpoints_can_still_form_soft_continuations() {
        let width = 17;
        let height = 17;
        let endpoints = vec![
            RidgeTopologyEndpoint {
                x: 4.0,
                y: 8.0,
                outward_direction: 0.0,
                confidence: 1.0,
                class: RidgeEndpointClass::Ordinary,
            },
            RidgeTopologyEndpoint {
                x: 12.0,
                y: 8.0,
                outward_direction: PI,
                confidence: 1.0,
                class: RidgeEndpointClass::Ordinary,
            },
        ];
        let skeleton = vec![false; width * height];
        let hard_ridge = vec![false; width * height];
        let mut uncertainty = vec![false; width * height];
        for x in 5..12 {
            uncertainty[8 * width + x] = true;
        }

        let supported = extract_soft_topology_events(
            &endpoints,
            &skeleton,
            &hard_ridge,
            &uncertainty,
            width,
            height,
        );

        assert!(
            supported
                .iter()
                .any(|event| event.kind == SoftTopologyKind::Continuation)
        );
    }
}
