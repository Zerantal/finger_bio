//! Descriptor matching, geometric verification, and image-overlap diagnostics.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use crate::{Feature, GrayImage};

/// Rigid two-dimensional transform from one patch coordinate system to another.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SimilarityTransform {
    pub angle: f64,
    pub tx: f64,
    pub ty: f64,
}

impl SimilarityTransform {
    pub const IDENTITY: Self = Self {
        angle: 0.0,
        tx: 0.0,
        ty: 0.0,
    };

    #[must_use]
    pub fn transform_point(self, x: f64, y: f64) -> (f64, f64) {
        let cosine = self.angle.cos();
        let sine = self.angle.sin();
        (
            x * cosine - y * sine + self.tx,
            x * sine + y * cosine + self.ty,
        )
    }

    #[must_use]
    pub fn inverse(self) -> Self {
        let angle = -self.angle;
        let cosine = angle.cos();
        let sine = angle.sin();
        Self {
            angle,
            tx: -(self.tx * cosine - self.ty * sine),
            ty: -(self.tx * sine + self.ty * cosine),
        }
    }

    /// Compose transforms as `self(other(point))`.
    #[must_use]
    pub fn compose(self, other: Self) -> Self {
        let (tx, ty) = self.transform_point(other.tx, other.ty);
        Self {
            angle: self.angle + other.angle,
            tx,
            ty,
        }
    }
}

/// Descriptor matching controls frozen from the Python benchmark defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchConfig {
    pub max_distance: usize,
    pub ratio: f64,
    pub mutual: bool,
    pub spectral_weight: f64,
    pub spectral_max_distance: f64,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            max_distance: 84,
            ratio: 0.85,
            mutual: true,
            spectral_weight: 0.0,
            spectral_max_distance: 9_999.0,
        }
    }
}

/// A tentative or geometrically verified feature correspondence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureMatch {
    pub a: usize,
    pub b: usize,
    pub distance: f64,
}

/// Deterministic RANSAC result.
#[derive(Clone, Debug, PartialEq)]
pub struct RansacResult {
    pub transform: SimilarityTransform,
    pub inliers: Vec<FeatureMatch>,
}

/// Neighborhood support around RANSAC inliers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NeighborConsistency {
    pub ratio: f64,
    pub hits: usize,
    pub total: usize,
}

/// Normalized cross-correlation over transformed image overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OverlapCorrelation {
    pub ncc: f64,
    pub pixels: usize,
}

#[must_use]
pub fn spectral_distance(first: &[f64], second: &[f64]) -> f64 {
    if first.is_empty() || second.is_empty() {
        return 0.0;
    }
    first
        .iter()
        .zip(second)
        .map(|(left, right)| (left - right) * (left - right))
        .sum::<f64>()
        .sqrt()
}

/// Match descriptors with a nearest-neighbor ratio test and optional mutual check.
#[must_use]
pub fn match_features(
    first: &[Feature],
    second: &[Feature],
    config: MatchConfig,
) -> Vec<FeatureMatch> {
    let mut ranked = ranked_best_matches(first, second, config);
    if config.mutual {
        let reverse: HashMap<_, _> = ranked_best_matches(second, first, config)
            .into_iter()
            .map(|candidate| (candidate.a, candidate.b))
            .collect();
        ranked.retain(|candidate| reverse.get(&candidate.b) == Some(&candidate.a));
    }
    ranked.sort_by(compare_matches);
    let mut used_second = HashSet::new();
    ranked
        .into_iter()
        .filter(|candidate| used_second.insert(candidate.b))
        .collect()
}

fn ranked_best_matches(
    first: &[Feature],
    second: &[Feature],
    config: MatchConfig,
) -> Vec<FeatureMatch> {
    let mut ranked = Vec::new();
    for (first_index, feature) in first.iter().enumerate() {
        let mut best_index = None;
        let mut best_distance = 1.0e9;
        let mut second_distance = 1.0e9;
        for (second_index, candidate) in second.iter().enumerate() {
            let spectral = spectral_distance(&feature.spectral, &candidate.spectral);
            if spectral > config.spectral_max_distance {
                continue;
            }
            let distance = feature.descriptor.hamming_distance(&candidate.descriptor) as f64
                + config.spectral_weight * spectral;
            if distance < best_distance {
                second_distance = best_distance;
                best_distance = distance;
                best_index = Some(second_index);
            } else if distance < second_distance {
                second_distance = distance;
            }
        }
        if let Some(second_index) = best_index
            && best_distance <= config.max_distance as f64
            && best_distance <= second_distance * config.ratio
        {
            ranked.push(FeatureMatch {
                a: first_index,
                b: second_index,
                distance: best_distance,
            });
        }
    }
    ranked.sort_by(compare_matches);
    ranked
}

fn compare_matches(left: &FeatureMatch, right: &FeatureMatch) -> std::cmp::Ordering {
    left.distance
        .total_cmp(&right.distance)
        .then_with(|| left.a.cmp(&right.a))
        .then_with(|| left.b.cmp(&right.b))
}

/// Verify tentative matches using deterministic orientation and feature-pair hypotheses.
#[must_use]
pub fn ransac_similarity(
    first: &[Feature],
    second: &[Feature],
    matches: &[FeatureMatch],
    max_error: f64,
) -> RansacResult {
    if matches.is_empty() {
        return RansacResult {
            transform: SimilarityTransform::IDENTITY,
            inliers: Vec::new(),
        };
    }
    let mut hypotheses = Vec::new();
    for candidate in matches {
        for extra in [0.0, PI] {
            let angle = angle_diff(second[candidate.b].angle, first[candidate.a].angle + extra);
            let rotated = SimilarityTransform {
                angle,
                ..SimilarityTransform::IDENTITY
            }
            .transform_point(first[candidate.a].x as f64, first[candidate.a].y as f64);
            hypotheses.push(SimilarityTransform {
                angle,
                tx: second[candidate.b].x as f64 - rotated.0,
                ty: second[candidate.b].y as f64 - rotated.1,
            });
        }
    }
    for first_match in 0..matches.len() {
        for second_match in first_match + 1..matches.len() {
            let left = matches[first_match];
            let right = matches[second_match];
            let first_dx = first[right.a].x as f64 - first[left.a].x as f64;
            let first_dy = first[right.a].y as f64 - first[left.a].y as f64;
            let second_dx = second[right.b].x as f64 - second[left.b].x as f64;
            let second_dy = second[right.b].y as f64 - second[left.b].y as f64;
            if first_dx * first_dx + first_dy * first_dy < 36.0
                || second_dx * second_dx + second_dy * second_dy < 36.0
            {
                continue;
            }
            let angle = angle_diff(second_dy.atan2(second_dx), first_dy.atan2(first_dx));
            let rotated = SimilarityTransform {
                angle,
                ..SimilarityTransform::IDENTITY
            }
            .transform_point(first[left.a].x as f64, first[left.a].y as f64);
            hypotheses.push(SimilarityTransform {
                angle,
                tx: second[left.b].x as f64 - rotated.0,
                ty: second[left.b].y as f64 - rotated.1,
            });
        }
    }

    let mut best = RansacResult {
        transform: SimilarityTransform::IDENTITY,
        inliers: Vec::new(),
    };
    for transform in hypotheses {
        let inliers: Vec<_> = matches
            .iter()
            .copied()
            .filter(|candidate| {
                let (x, y) = transform
                    .transform_point(first[candidate.a].x as f64, first[candidate.a].y as f64);
                (x - second[candidate.b].x as f64).hypot(y - second[candidate.b].y as f64)
                    <= max_error
            })
            .collect();
        let new_distance: f64 = inliers.iter().map(|candidate| candidate.distance).sum();
        let old_distance: f64 = best
            .inliers
            .iter()
            .map(|candidate| candidate.distance)
            .sum();
        if inliers.len() > best.inliers.len()
            || (inliers.len() == best.inliers.len()
                && !inliers.is_empty()
                && new_distance < old_distance)
        {
            best = RansacResult { transform, inliers };
        }
    }
    best
}

#[must_use]
pub fn transform_residuals(
    first: &[Feature],
    second: &[Feature],
    matches: &[FeatureMatch],
    transform: SimilarityTransform,
) -> Vec<f64> {
    matches
        .iter()
        .map(|candidate| {
            let (x, y) =
                transform.transform_point(first[candidate.a].x as f64, first[candidate.a].y as f64);
            (x - second[candidate.b].x as f64).hypot(y - second[candidate.b].y as f64)
        })
        .collect()
}

#[must_use]
pub fn patch_overlap_ratio(
    width: usize,
    height: usize,
    transform: SimilarityTransform,
    step: usize,
) -> f64 {
    let mut total = 0_usize;
    let mut inside = 0_usize;
    for y in (0..height).step_by(step.max(1)) {
        for x in (0..width).step_by(step.max(1)) {
            total += 1;
            let (mapped_x, mapped_y) = transform.transform_point(x as f64 + 0.5, y as f64 + 0.5);
            if mapped_x >= 0.0
                && mapped_y >= 0.0
                && mapped_x < width as f64
                && mapped_y < height as f64
            {
                inside += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        inside as f64 / total as f64
    }
}

#[must_use]
pub fn image_overlap_ncc(
    first: &GrayImage,
    second: &GrayImage,
    transform: SimilarityTransform,
    step: usize,
) -> OverlapCorrelation {
    if first.dimensions() != second.dimensions() {
        return OverlapCorrelation::default();
    }
    let mut first_values = Vec::new();
    let mut second_values = Vec::new();
    for y in (0..first.height()).step_by(step.max(1)) {
        for x in (0..first.width()).step_by(step.max(1)) {
            let (mapped_x, mapped_y) = transform.transform_point(x as f64 + 0.5, y as f64 + 0.5);
            if mapped_x < 0.0
                || mapped_y < 0.0
                || mapped_x > (first.width() - 1) as f64
                || mapped_y > (first.height() - 1) as f64
            {
                continue;
            }
            first_values.push(f64::from(first.pixels()[y * first.width() + x]));
            second_values.push(sample_bilinear(second, mapped_x, mapped_y));
        }
    }
    let pixels = first_values.len();
    if pixels < 2 {
        return OverlapCorrelation { ncc: 0.0, pixels };
    }
    let first_mean = first_values.iter().sum::<f64>() / pixels as f64;
    let second_mean = second_values.iter().sum::<f64>() / pixels as f64;
    let mut first_variance = 0.0;
    let mut second_variance = 0.0;
    let mut covariance = 0.0;
    for (first_value, second_value) in first_values.iter().zip(&second_values) {
        let first_delta = first_value - first_mean;
        let second_delta = second_value - second_mean;
        first_variance += first_delta * first_delta;
        second_variance += second_delta * second_delta;
        covariance += first_delta * second_delta;
    }
    let denominator = (first_variance * second_variance).sqrt();
    OverlapCorrelation {
        ncc: if denominator <= 1.0e-9 {
            0.0
        } else {
            covariance / denominator
        },
        pixels,
    }
}

/// Compute overlap NCC using only mutually supported foreground pixels.
///
/// Confidence is the minimum of the two aligned masks. Samples below ten per
/// cent confidence are discarded and the remainder contribute proportionally.
#[must_use]
pub fn image_overlap_ncc_masked(
    first: &GrayImage,
    first_foreground: &GrayImage,
    second: &GrayImage,
    second_foreground: &GrayImage,
    transform: SimilarityTransform,
    step: usize,
) -> OverlapCorrelation {
    if first.dimensions() != second.dimensions()
        || first.dimensions() != first_foreground.dimensions()
        || second.dimensions() != second_foreground.dimensions()
    {
        return OverlapCorrelation::default();
    }
    let mut samples = Vec::new();
    for y in (0..first.height()).step_by(step.max(1)) {
        for x in (0..first.width()).step_by(step.max(1)) {
            let (mapped_x, mapped_y) = transform.transform_point(x as f64 + 0.5, y as f64 + 0.5);
            if mapped_x < 0.0
                || mapped_y < 0.0
                || mapped_x > (first.width() - 1) as f64
                || mapped_y > (first.height() - 1) as f64
            {
                continue;
            }
            let first_confidence =
                f64::from(first_foreground.pixels()[y * first.width() + x]) / 255.0;
            let second_confidence = sample_bilinear(second_foreground, mapped_x, mapped_y) / 255.0;
            let weight = first_confidence.min(second_confidence);
            if weight < 0.1 {
                continue;
            }
            samples.push((
                f64::from(first.pixels()[y * first.width() + x]),
                sample_bilinear(second, mapped_x, mapped_y),
                weight,
            ));
        }
    }
    let pixels = samples.len();
    let weight_sum = samples.iter().map(|sample| sample.2).sum::<f64>();
    if pixels < 2 || weight_sum <= f64::EPSILON {
        return OverlapCorrelation { ncc: 0.0, pixels };
    }
    let first_mean = samples
        .iter()
        .map(|sample| sample.0 * sample.2)
        .sum::<f64>()
        / weight_sum;
    let second_mean = samples
        .iter()
        .map(|sample| sample.1 * sample.2)
        .sum::<f64>()
        / weight_sum;
    let mut first_variance = 0.0;
    let mut second_variance = 0.0;
    let mut covariance = 0.0;
    for (first_value, second_value, weight) in samples {
        let first_delta = first_value - first_mean;
        let second_delta = second_value - second_mean;
        first_variance += weight * first_delta * first_delta;
        second_variance += weight * second_delta * second_delta;
        covariance += weight * first_delta * second_delta;
    }
    let denominator = (first_variance * second_variance).sqrt();
    OverlapCorrelation {
        ncc: if denominator <= 1.0e-9 {
            0.0
        } else {
            covariance / denominator
        },
        pixels,
    }
}

fn sample_bilinear(image: &GrayImage, x: f64, y: f64) -> f64 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fraction_x = x - x0 as f64;
    let fraction_y = y - y0 as f64;
    let top = f64::from(image.pixels()[y0 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(image.pixels()[y0 * image.width() + x1]) * fraction_x;
    let bottom = f64::from(image.pixels()[y1 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(image.pixels()[y1 * image.width() + x1]) * fraction_x;
    top * (1.0 - fraction_y) + bottom * fraction_y
}

#[must_use]
pub fn neighbor_consistency(
    first: &[Feature],
    second: &[Feature],
    inliers: &[FeatureMatch],
    transform: SimilarityTransform,
    radius: f64,
    position_tolerance: f64,
    angle_tolerance: f64,
) -> NeighborConsistency {
    let mut result = NeighborConsistency::default();
    for inlier in inliers {
        let base = &first[inlier.a];
        for (neighbor_index, neighbor) in first.iter().enumerate() {
            if neighbor_index == inlier.a {
                continue;
            }
            let dx = neighbor.x as f64 - base.x as f64;
            let dy = neighbor.y as f64 - base.y as f64;
            if dx * dx + dy * dy > radius * radius {
                continue;
            }
            result.total += 1;
            let mapped = transform.transform_point(neighbor.x as f64, neighbor.y as f64);
            let found = second.iter().any(|gallery| {
                let gallery_dx = gallery.x as f64 - mapped.0;
                let gallery_dy = gallery.y as f64 - mapped.1;
                gallery_dx * gallery_dx + gallery_dy * gallery_dy
                    <= position_tolerance * position_tolerance
                    && transformed_axial_delta(neighbor.angle, transform.angle, gallery.angle)
                        <= angle_tolerance
            });
            if found {
                result.hits += 1;
            }
        }
    }
    if result.total != 0 {
        result.ratio = result.hits as f64 / result.total as f64;
    }
    result
}

#[must_use]
pub fn feature_spread(features: &[&Feature]) -> f64 {
    if features.len() < 2 {
        return 0.0;
    }
    let mean_x =
        features.iter().map(|feature| feature.x as f64).sum::<f64>() / features.len() as f64;
    let mean_y =
        features.iter().map(|feature| feature.y as f64).sum::<f64>() / features.len() as f64;
    (features
        .iter()
        .map(|feature| {
            let dx = feature.x as f64 - mean_x;
            let dy = feature.y as f64 - mean_y;
            dx * dx + dy * dy
        })
        .sum::<f64>()
        / features.len() as f64)
        .max(0.0)
        .sqrt()
}

#[must_use]
pub fn edge_geometry_score(
    inliers: usize,
    average_hamming: f64,
    residual_rms: f64,
    ransac_error: f64,
    overlap: f64,
    neighbor_ratio: f64,
) -> f64 {
    let inlier_term = clamp01(inliers as f64 / 6.0);
    let hamming_term = if inliers == 0 {
        0.0
    } else {
        clamp01(1.0 - average_hamming / 48.0)
    };
    let residual_term = if inliers == 0 {
        0.0
    } else {
        clamp01(1.0 - residual_rms / ransac_error.max(1.0))
    };
    100.0
        * (0.25 * inlier_term
            + 0.20 * hamming_term
            + 0.20 * residual_term
            + 0.20 * overlap
            + 0.15 * neighbor_ratio)
}

#[must_use]
pub fn angle_diff(first: f64, second: f64) -> f64 {
    (first - second + PI).rem_euclid(2.0 * PI) - PI
}

#[must_use]
pub fn axial_angle_delta(first: f64, second: f64) -> f64 {
    let mut delta = angle_diff(first, second).abs();
    if delta > PI / 2.0 {
        delta = PI - delta;
    }
    delta
}

fn transformed_axial_delta(first: f64, transform: f64, second: f64) -> f64 {
    axial_angle_delta(first + transform, second)
}

fn clamp01(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FeatureConfig, ImageDimensions, extract_features};

    fn procedural_image() -> GrayImage {
        let dimensions = ImageDimensions {
            width: 64,
            height: 80,
        };
        GrayImage::new(
            dimensions,
            (0..dimensions.height)
                .flat_map(|y| {
                    (0..dimensions.width).map(move |x| ((x * 31 + y * 17 + x * y * 3) % 256) as u8)
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn matches_translated_feature_sets_and_recovers_transform() {
        let mut first = extract_features(&procedural_image(), FeatureConfig::default())
            .unwrap()
            .features;
        first.truncate(8);
        let mut second = first.clone();
        for feature in &mut second {
            feature.x += 5;
            feature.y += 3;
        }
        let matches = match_features(&first, &second, MatchConfig::default());
        assert_eq!(matches.len(), first.len());
        let result = ransac_similarity(&first, &second, &matches, 0.01);
        assert_eq!(result.inliers.len(), first.len());
        assert!(result.transform.angle.abs() < 1.0e-12);
        assert!((result.transform.tx - 5.0).abs() < 1.0e-12);
        assert!((result.transform.ty - 3.0).abs() < 1.0e-12);
    }

    #[test]
    fn overlap_correlation_matches_half_pixel_python_sampling() {
        let image = procedural_image();
        let overlap = image_overlap_ncc(&image, &image, SimilarityTransform::IDENTITY, 2);
        assert_eq!(overlap.pixels, 1_280);
        assert!((overlap.ncc - 0.439_329_460_107_610_7).abs() < 1.0e-12);
    }

    #[test]
    fn masked_overlap_ignores_disagreeing_background() {
        let dimensions = ImageDimensions {
            width: 32,
            height: 32,
        };
        let first_pixels: Vec<_> = (0..dimensions.height)
            .flat_map(|y| (0..dimensions.width).map(move |x| ((x * 19 + y * 31) % 256) as u8))
            .collect();
        let mut second_pixels: Vec<_> = first_pixels.iter().map(|value| 255 - value).collect();
        let mut mask = vec![0; dimensions.pixel_count()];
        for y in 8..24 {
            for x in 8..24 {
                let index = y * dimensions.width + x;
                second_pixels[index] = first_pixels[index];
                mask[index] = 255;
            }
        }
        let first = GrayImage::new(dimensions, first_pixels).unwrap();
        let second = GrayImage::new(dimensions, second_pixels).unwrap();
        let foreground = GrayImage::new(dimensions, mask).unwrap();
        let overlap = image_overlap_ncc_masked(
            &first,
            &foreground,
            &second,
            &foreground,
            SimilarityTransform::IDENTITY,
            1,
        );
        let unmasked = image_overlap_ncc(&first, &second, SimilarityTransform::IDENTITY, 1);

        assert!(overlap.pixels > 150);
        assert!(overlap.ncc > 0.6);
        assert!(overlap.ncc > unmasked.ncc.abs() + 0.2);
    }
}
