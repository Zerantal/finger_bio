//! Rotation-aware keypoint and local descriptor extraction.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::error::Error;
use std::f64::consts::PI;
use std::fmt;
use std::sync::OnceLock;

use crate::GrayImage;
use crate::preprocess::{
    PreprocessError, apply_confidence, foreground_confidence, gabor_bank_default, invert,
    local_standardize_default, orientation_and_coherence_default, ridge_foreground_confidence,
    sobel_gradients,
};

const PATCH_RADIUS: isize = 8;
const PATCH_SIDE: usize = 17;
const DESCRIPTOR_BITS: usize = 256;
const SPECTRAL_COEFFICIENTS: usize = 5;

/// The local binary descriptor construction strategy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DescriptorMode {
    /// Deterministic, spatially separated pixel-pair comparisons.
    #[default]
    Random,
    /// Random descriptor followed by an 80-bit neighborhood descriptor.
    Context,
    /// Random comparisons combined with cell intensity and gradient profiles.
    Hybrid,
    /// Cell intensity and gradient profiles, filled with random comparisons.
    Profile,
    /// Hybrid appearance bits plus ridge-structure, curvature, and spacing cues.
    Structural,
}

/// Keypoint and descriptor extraction parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureConfig {
    pub max_features: usize,
    pub min_response_percentile: f64,
    pub min_coherence: f64,
    pub border: usize,
    pub nonmax_radius: usize,
    pub descriptor_mode: DescriptorMode,
    pub topology_polarity: TopologyPolarity,
    pub foreground: ForegroundConfig,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            max_features: 32,
            min_response_percentile: 75.0,
            min_coherence: 0.18,
            border: 10,
            nonmax_radius: 4,
            descriptor_mode: DescriptorMode::Random,
            topology_polarity: TopologyPolarity::BrightLines,
            foreground: ForegroundConfig::default(),
        }
    }
}

/// Which Gabor polarity should be skeletonized for topology diagnostics.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TopologyPolarity {
    /// Follow dark Gabor lines. This is the historical behavior and is exposed
    /// by frame-stitch as `--invert-topology-polarity`.
    DarkLines,
    /// Follow bright Gabor lines by inverting the topology source image before
    /// thresholding/skeletonization. Appearance descriptors are not inverted.
    #[default]
    BrightLines,
}

/// Soft foreground segmentation and descriptor support controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForegroundConfig {
    pub enabled: bool,
    pub ridge_filter: bool,
    pub radius: usize,
    pub low_stddev: f64,
    pub high_stddev: f64,
    pub smooth_radius: usize,
    pub erosion_radius: usize,
    pub min_center_confidence: f64,
    pub min_descriptor_support: f64,
}

impl Default for ForegroundConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ridge_filter: false,
            radius: 7,
            low_stddev: 5.0,
            high_stddev: 12.0,
            smooth_radius: 2,
            erosion_radius: 2,
            min_center_confidence: 0.15,
            min_descriptor_support: 0.25,
        }
    }
}

/// A packed binary descriptor, with the first comparison in the high bit.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct BinaryDescriptor {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BinaryDescriptor {
    fn from_bits(bits: &[bool]) -> Self {
        let mut bytes = vec![0_u8; bits.len().div_ceil(8)];
        for (index, bit) in bits.iter().enumerate() {
            if *bit {
                bytes[index / 8] |= 1 << (7 - index % 8);
            }
        }
        Self {
            bytes,
            bit_len: bits.len(),
        }
    }

    fn append(&mut self, other: &Self) {
        if self.bit_len % 8 == 0 {
            self.bytes.extend_from_slice(&other.bytes);
            self.bit_len += other.bit_len;
            return;
        }
        let mut bits = self.bits();
        bits.extend(other.bits());
        *self = Self::from_bits(&bits);
    }

    fn bits(&self) -> Vec<bool> {
        (0..self.bit_len)
            .map(|index| self.bytes[index / 8] & (1 << (7 - index % 8)) != 0)
            .collect()
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[must_use]
    pub const fn bit_len(&self) -> usize {
        self.bit_len
    }

    #[must_use]
    pub fn count_ones(&self) -> usize {
        self.bits().into_iter().filter(|bit| *bit).count()
    }

    #[must_use]
    pub fn balance(&self) -> f64 {
        if self.bit_len == 0 {
            return 0.0;
        }
        let ratio = self.count_ones() as f64 / self.bit_len as f64;
        ratio.min(1.0 - ratio) * 2.0
    }

    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let nibble_count = self.bit_len.div_ceil(4);
        let mut output = String::with_capacity(nibble_count);
        for nibble_index in 0..nibble_count {
            let mut nibble = 0_u8;
            for bit_offset in 0..4 {
                let bit_index = nibble_index * 4 + bit_offset;
                if bit_index < self.bit_len
                    && self.bytes[bit_index / 8] & (1 << (7 - bit_index % 8)) != 0
                {
                    nibble |= 1 << (3 - bit_offset);
                }
            }
            output.push(char::from(HEX[usize::from(nibble)]));
        }
        output
    }

    /// Count differing bits, including any unmatched trailing bits.
    #[must_use]
    pub fn hamming_distance(&self, other: &Self) -> usize {
        let shared_bits = self.bit_len.min(other.bit_len);
        let full_bytes = shared_bits / 8;
        let mut distance = self.bytes[..full_bytes]
            .iter()
            .zip(&other.bytes[..full_bytes])
            .map(|(left, right)| (left ^ right).count_ones() as usize)
            .sum::<usize>();
        let remaining = shared_bits % 8;
        if remaining != 0 {
            let mask = u8::MAX << (8 - remaining);
            distance +=
                ((self.bytes[full_bytes] ^ other.bytes[full_bytes]) & mask).count_ones() as usize;
        }
        distance + self.bit_len.abs_diff(other.bit_len)
    }
}

/// A detected ridge keypoint and its rotation-aware descriptors.
#[derive(Clone, Debug, PartialEq)]
pub struct Feature {
    pub x: usize,
    pub y: usize,
    pub angle: f64,
    pub response: f64,
    pub coherence: f64,
    pub descriptor: BinaryDescriptor,
    pub patch_stddev: f64,
    pub spectral: Vec<f64>,
}

/// A sparse ridge-topology event extracted before descriptor matching.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeTopologyKind {
    Ending,
    Bifurcation,
    Gap,
}

/// Boundary-aware ridge topology retained for diagnostics and future matching.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeTopologyEvent {
    pub kind: RidgeTopologyKind,
    pub x: f64,
    pub y: f64,
    pub other_x: Option<f64>,
    pub other_y: Option<f64>,
    pub confidence: f64,
    pub boundary_distance: f64,
    pub directions: Vec<f64>,
    pub gap_length: Option<f64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TopologyJunctionRejectionReason {
    NoAnchor,
    LowConfidence,
    NearBoundary,
    InsufficientSustainedBranches,
    InvalidBranchGeometry,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopologyJunctionRejection {
    pub reason: TopologyJunctionRejectionReason,
    pub seed_x: f64,
    pub seed_y: f64,
    pub x: f64,
    pub y: f64,
    pub confidence: f64,
    pub foreground_confidence: f64,
    pub boundary_distance: f64,
    pub raw_branch_count: usize,
    pub sustained_branch_count: usize,
    pub raw_branch_lengths: Vec<f64>,
    pub sustained_branch_lengths: Vec<f64>,
    pub raw_branch_directions: Vec<f64>,
    pub sustained_branch_directions: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeEndpointClass {
    Ordinary,
    BorderTruncated,
    UncertaintyTruncated,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RidgeTopologyEndpoint {
    pub x: f64,
    pub y: f64,
    pub outward_direction: f64,
    pub confidence: f64,
    pub class: RidgeEndpointClass,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SoftTopologyKind {
    Continuation,
    Junction,
    BranchAnomaly,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SoftTopologyEvent {
    pub kind: SoftTopologyKind,
    pub x: f64,
    pub y: f64,
    pub other_x: Option<f64>,
    pub other_y: Option<f64>,
    pub confidence: f64,
    pub directions: Vec<f64>,
    pub length: f64,
    pub uncertainty_fraction: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopologyExtraction {
    pub binary: GrayImage,
    pub uncertainty: GrayImage,
    pub skeleton: GrayImage,
    pub junction_candidates: Vec<RidgeTopologyEvent>,
    pub junction_rejections: Vec<TopologyJunctionRejection>,
    pub trace_mask: GrayImage,
    pub trace_junction_candidates: Vec<RidgeTopologyEvent>,
    pub endpoints: Vec<RidgeTopologyEndpoint>,
    pub soft_topology: Vec<SoftTopologyEvent>,
    pub topology: Vec<RidgeTopologyEvent>,
}

/// Feature extraction output and reusable intermediate maps.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureExtraction {
    pub features: Vec<Feature>,
    pub normalized: GrayImage,
    pub gabor: GrayImage,
    pub gabor_masked: GrayImage,
    pub foreground: GrayImage,
    pub foreground_coverage: f64,
    pub response: Vec<f64>,
    pub topology_binary: GrayImage,
    pub topology_uncertainty: GrayImage,
    pub topology_skeleton: GrayImage,
    pub topology_junction_candidates: Vec<RidgeTopologyEvent>,
    pub topology_junction_rejections: Vec<TopologyJunctionRejection>,
    pub topology_trace_mask: GrayImage,
    pub topology_trace_junction_candidates: Vec<RidgeTopologyEvent>,
    pub topology_endpoints: Vec<RidgeTopologyEndpoint>,
    pub topology_soft: Vec<SoftTopologyEvent>,
    pub topology: Vec<RidgeTopologyEvent>,
    pub topology_orientation: Vec<f64>,
    pub topology_coherence: Vec<f64>,
}

/// Invalid feature extraction configuration or preprocessing failure.
#[derive(Clone, Debug, PartialEq)]
pub enum FeatureError {
    InvalidConfig(&'static str),
    Preprocess(PreprocessError),
}

impl fmt::Display for FeatureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => {
                write!(formatter, "invalid feature configuration: {message}")
            }
            Self::Preprocess(error) => write!(formatter, "feature preprocessing failed: {error}"),
        }
    }
}

impl Error for FeatureError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Preprocess(error) => Some(error),
            Self::InvalidConfig(_) => None,
        }
    }
}

impl From<PreprocessError> for FeatureError {
    fn from(value: PreprocessError) -> Self {
        Self::Preprocess(value)
    }
}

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

#[derive(Clone, Copy, Debug)]
struct Candidate {
    score: f64,
    x: usize,
    y: usize,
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

fn sobel_magnitude(image: &GrayImage) -> Vec<f64> {
    let gradients = sobel_gradients(image);
    gradients
        .horizontal()
        .iter()
        .zip(gradients.vertical())
        .map(|(horizontal, vertical)| (horizontal * horizontal + vertical * vertical).sqrt())
        .collect()
}

fn nonmax_keypoints(
    width: usize,
    height: usize,
    response: &[f64],
    coherence: &[f64],
    foreground: &[f64],
    config: FeatureConfig,
) -> Vec<Candidate> {
    let mut ordered: Vec<_> = response
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            !config.foreground.enabled
                || foreground[*index] >= config.foreground.min_center_confidence
        })
        .map(|(_, value)| *value)
        .collect();
    if ordered.is_empty() {
        return Vec::new();
    }
    ordered.sort_by(f64::total_cmp);
    let threshold_index =
        ((ordered.len() - 1) as f64 * config.min_response_percentile / 100.0) as usize;
    let threshold = ordered[threshold_index];
    let mut candidates = Vec::new();

    for y in config.border..height - config.border {
        for x in config.border..width - config.border {
            let index = y * width + x;
            let value = response[index];
            if value < threshold || coherence[index] < config.min_coherence {
                continue;
            }
            if config.foreground.enabled
                && (foreground[index] < config.foreground.min_center_confidence
                    || descriptor_foreground_support(foreground, width, x, y)
                        < config.foreground.min_descriptor_support)
            {
                continue;
            }
            let y_start = y.saturating_sub(config.nonmax_radius).max(config.border);
            let y_end = (y + config.nonmax_radius + 1).min(height - config.border);
            let x_start = x.saturating_sub(config.nonmax_radius).max(config.border);
            let x_end = (x + config.nonmax_radius + 1).min(width - config.border);
            let local_maximum = (y_start..y_end)
                .all(|yy| (x_start..x_end).all(|xx| response[yy * width + xx] <= value));
            if local_maximum {
                candidates.push(Candidate {
                    score: value * (0.5 + coherence[index]),
                    x,
                    y,
                });
            }
        }
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| right.x.cmp(&left.x))
            .then_with(|| right.y.cmp(&left.y))
    });
    let minimum_distance_squared = config.nonmax_radius * config.nonmax_radius;
    let mut selected: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        if selected.iter().all(|other| {
            let dx = candidate.x.abs_diff(other.x);
            let dy = candidate.y.abs_diff(other.y);
            dx * dx + dy * dy >= minimum_distance_squared
        }) {
            selected.push(candidate);
            if selected.len() >= config.max_features {
                break;
            }
        }
    }
    selected
}

fn descriptor_foreground_support(foreground: &[f64], width: usize, x: usize, y: usize) -> f64 {
    let mut total = 0.0;
    for yy in y - PATCH_RADIUS as usize..=y + PATCH_RADIUS as usize {
        let row = yy * width;
        for xx in x - PATCH_RADIUS as usize..=x + PATCH_RADIUS as usize {
            total += foreground[row + xx];
        }
    }
    total / (PATCH_SIDE * PATCH_SIDE) as f64
}

fn sample_bilinear(image: &GrayImage, x: f64, y: f64) -> f64 {
    if x < 0.0 || y < 0.0 || x > (image.width() - 1) as f64 || y > (image.height() - 1) as f64 {
        return 128.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fraction_x = x - x0 as f64;
    let fraction_y = y - y0 as f64;
    let pixels = image.pixels();
    let top = f64::from(pixels[y0 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(pixels[y0 * image.width() + x1]) * fraction_x;
    let bottom = f64::from(pixels[y1 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(pixels[y1 * image.width() + x1]) * fraction_x;
    top * (1.0 - fraction_y) + bottom * fraction_y
}

fn sample_oriented_patch(image: &GrayImage, x: usize, y: usize, angle: f64) -> Vec<f64> {
    let cosine = angle.cos();
    let sine = angle.sin();
    let mut values = Vec::with_capacity(PATCH_SIDE * PATCH_SIDE);
    for patch_y in -PATCH_RADIUS..=PATCH_RADIUS {
        for patch_x in -PATCH_RADIUS..=PATCH_RADIUS {
            let patch_x = patch_x as f64;
            let patch_y = patch_y as f64;
            let sample_x = x as f64 + patch_x * cosine - patch_y * sine;
            let sample_y = y as f64 + patch_x * sine + patch_y * cosine;
            values.push(sample_bilinear(image, sample_x, sample_y));
        }
    }
    values
}

fn normalized_patch(values: &[f64]) -> (Vec<f64>, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64;
    let stddev = variance.max(1.0).sqrt();
    (
        values.iter().map(|value| (value - mean) / stddev).collect(),
        stddev,
    )
}

fn descriptor_pairs(count: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(count);
    let mut state = 0x5f37_59df_u64;
    let total = PATCH_SIDE * PATCH_SIDE;
    while pairs.len() < count {
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let first = state as usize % total;
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let second = state as usize % total;
        let first_x = first % PATCH_SIDE;
        let first_y = first / PATCH_SIDE;
        let second_x = second % PATCH_SIDE;
        let second_y = second / PATCH_SIDE;
        let dx = first_x.abs_diff(second_x);
        let dy = first_y.abs_diff(second_y);
        if dx * dx + dy * dy >= 16 {
            pairs.push((first, second));
        }
    }
    pairs
}

fn random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(DESCRIPTOR_BITS))
}

fn hybrid_random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(128))
}

fn structural_random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(80))
}

fn cell_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| {
        let cells = 5_usize;
        let mut pairs = Vec::with_capacity(96);
        'outer: for separation in (1..cells).rev() {
            for first_y in 0..cells {
                for first_x in 0..cells {
                    let first = first_y * cells + first_x;
                    for second_y in 0..cells {
                        for second_x in 0..cells {
                            let second = second_y * cells + second_x;
                            if first >= second {
                                continue;
                            }
                            let dx = first_x.abs_diff(second_x);
                            let dy = first_y.abs_diff(second_y);
                            if dx * dx + dy * dy >= separation * separation {
                                pairs.push((first, second));
                                if pairs.len() >= 96 {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs
    })
}

fn signal_pairs(total: usize, count: usize, min_separation: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(count);
    let mut state = 0x3141_5926_u64;
    while pairs.len() < count {
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let first = state as usize % total;
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let second = state as usize % total;
        if first == second || first.abs_diff(second) < min_separation {
            continue;
        }
        pairs.push((first, second));
    }
    pairs
}

fn structural_signal_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| signal_pairs(64, 112, 2))
}

fn descriptor_from_patch(values: &[f64], mode: DescriptorMode) -> (BinaryDescriptor, f64) {
    let (normalized, stddev) = normalized_patch(values);
    let mut bits = Vec::with_capacity(DESCRIPTOR_BITS);
    if matches!(mode, DescriptorMode::Random | DescriptorMode::Context) {
        bits.extend(
            random_pairs()
                .iter()
                .map(|(first, second)| normalized[*first] >= normalized[*second]),
        );
        return (BinaryDescriptor::from_bits(&bits), stddev);
    }

    if mode == DescriptorMode::Structural {
        bits.extend(
            structural_random_pairs()
                .iter()
                .map(|(first, second)| normalized[*first] >= normalized[*second]),
        );
        let signals = structural_signals(&normalized);
        bits.extend(
            structural_signal_pairs()
                .iter()
                .map(|(first, second)| signals[*first] >= signals[*second]),
        );
        let cell_mean_average = signals[..25].iter().sum::<f64>() / 25.0;
        bits.extend(
            signals[..25]
                .iter()
                .map(|value| *value >= cell_mean_average),
        );
        let center_average = signals[25..30].iter().sum::<f64>() / 5.0;
        bits.extend(signals[25..30].iter().map(|value| *value >= center_average));
        let spread_average = signals[30..35].iter().sum::<f64>() / 5.0;
        bits.extend(signals[30..35].iter().map(|value| *value >= spread_average));
        let band_transition_average = signals[35..40].iter().sum::<f64>() / 5.0;
        bits.extend(
            signals[35..40]
                .iter()
                .map(|value| *value >= band_transition_average),
        );
        let curvature_average = signals[40..45].iter().sum::<f64>() / 5.0;
        bits.extend(
            signals[40..45]
                .iter()
                .map(|value| *value >= curvature_average),
        );
        let spacing_average = signals[45..48].iter().sum::<f64>() / 3.0;
        bits.extend(
            signals[45..48]
                .iter()
                .map(|value| *value >= spacing_average),
        );
        let ending_average = signals[48..56].iter().sum::<f64>() / 8.0;
        bits.extend(signals[48..56].iter().map(|value| *value >= ending_average));
        let bifurcation_average = signals[56..64].iter().sum::<f64>() / 8.0;
        bits.extend(
            signals[56..64]
                .iter()
                .map(|value| *value >= bifurcation_average),
        );
        debug_assert_eq!(bits.len(), DESCRIPTOR_BITS);
        return (BinaryDescriptor::from_bits(&bits), stddev);
    }

    if mode == DescriptorMode::Hybrid {
        bits.extend(
            hybrid_random_pairs()
                .iter()
                .map(|(first, second)| normalized[*first] >= normalized[*second]),
        );
    }
    let (cell_means, cell_gradients) = patch_cell_stats(&normalized);
    bits.extend(
        cell_pairs()
            .iter()
            .map(|(first, second)| cell_means[*first] >= cell_means[*second]),
    );
    bits.extend(
        cell_pairs()[..48]
            .iter()
            .map(|(first, second)| cell_gradients[*first] >= cell_gradients[*second]),
    );

    let ring_mean = cell_means
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != 12)
        .map(|(_, value)| value)
        .sum::<f64>()
        / 24.0;
    let gradient_ring_mean = cell_gradients
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != 12)
        .map(|(_, value)| value)
        .sum::<f64>()
        / 24.0;
    bits.push(cell_means[12] >= ring_mean);
    bits.push(cell_gradients[12] >= gradient_ring_mean);

    let fill_pairs = if mode == DescriptorMode::Profile {
        random_pairs()
    } else {
        &random_pairs()[128..]
    };
    for (first, second) in fill_pairs {
        if bits.len() >= DESCRIPTOR_BITS {
            break;
        }
        bits.push(normalized[*first] >= normalized[*second]);
    }
    bits.truncate(DESCRIPTOR_BITS);
    (BinaryDescriptor::from_bits(&bits), stddev)
}

fn patch_cell_stats(normalized: &[f64]) -> (Vec<f64>, Vec<f64>) {
    const CELLS: usize = 5;
    let mut sums = [0.0; CELLS * CELLS];
    let mut gradient_sums = [0.0; CELLS * CELLS];
    let mut counts = [0_usize; CELLS * CELLS];
    for y in 0..PATCH_SIDE {
        let cell_y = (y * CELLS / PATCH_SIDE).min(CELLS - 1);
        for x in 0..PATCH_SIDE {
            let cell_x = (x * CELLS / PATCH_SIDE).min(CELLS - 1);
            let cell = cell_y * CELLS + cell_x;
            let index = y * PATCH_SIDE + x;
            sums[cell] += normalized[index];
            counts[cell] += 1;
            if x > 0 && x < PATCH_SIDE - 1 && y > 0 && y < PATCH_SIDE - 1 {
                let horizontal = normalized[index + 1] - normalized[index - 1];
                let vertical = normalized[index + PATCH_SIDE] - normalized[index - PATCH_SIDE];
                gradient_sums[cell] += (horizontal * horizontal + vertical * vertical).sqrt();
            }
        }
    }
    let means = sums
        .iter()
        .zip(&counts)
        .map(|(sum, count)| sum / (*count).max(1) as f64)
        .collect();
    let gradient_means = gradient_sums
        .iter()
        .zip(&counts)
        .map(|(sum, count)| sum / (*count).max(1) as f64)
        .collect();
    (means, gradient_means)
}

fn structural_signals(normalized: &[f64]) -> Vec<f64> {
    let (cell_means, _) = patch_cell_stats(normalized);
    let row_darkness = ridge_darkness_profile_rows(normalized);
    let binary = ridge_binary_patch(normalized);
    let skeleton = skeletonize_patch(&binary);
    let band_centers = band_centers_of_darkness(normalized);
    let band_spreads = band_darkness_spreads(normalized, &band_centers);
    let band_transitions = band_crossing_counts(&binary);
    let curvatures = band_center_curvatures(&band_centers);
    let spacing = ridge_spacing_stats(&row_darkness);
    let (endings, bifurcations) = skeleton_minutiae_sectors(&skeleton);

    let mut signals = Vec::with_capacity(64);
    signals.extend(cell_means);
    signals.extend(band_centers);
    signals.extend(band_spreads);
    signals.extend(band_transitions);
    signals.extend(curvatures);
    signals.extend(spacing);
    signals.extend(endings);
    signals.extend(bifurcations);
    signals
}

fn ridge_darkness_profile_rows(normalized: &[f64]) -> Vec<f64> {
    (0..PATCH_SIDE)
        .map(|y| {
            let row = &normalized[y * PATCH_SIDE..(y + 1) * PATCH_SIDE];
            row.iter().map(|value| (-*value).max(0.0)).sum::<f64>() / PATCH_SIDE as f64
        })
        .collect()
}

fn ridge_binary_patch(normalized: &[f64]) -> Vec<bool> {
    normalized.iter().map(|value| *value < 0.0).collect()
}

#[cfg(test)]
fn extract_ridge_topology(gabor: &GrayImage, ridge_confidence: &[f64]) -> TopologyExtraction {
    let orientation = orientation_and_coherence_default(gabor);
    extract_ridge_topology_with_orientation(
        gabor,
        ridge_confidence,
        ridge_confidence,
        orientation.orientations(),
        orientation.coherence(),
    )
}

fn extract_ridge_topology_with_orientation(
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
    let (junction_candidates, junction_rejections) = topology_bifurcation_analysis(
        &skeleton,
        ridge_confidence,
        contact_confidence,
        width,
        height,
        false,
    );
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
    let mut soft_topology = soft_topology;
    soft_topology.extend(soft_junction_events_from_relaxed_candidates(
        &relaxed_junction_candidates,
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

fn boolean_image(width: usize, height: usize, mask: &[bool]) -> GrayImage {
    GrayImage::new(
        crate::ImageDimensions { width, height },
        mask.iter()
            .map(|value| if *value { 255 } else { 0 })
            .collect(),
    )
    .expect("boolean mask dimensions should match the image")
}

fn remove_small_skeleton_components(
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

fn prune_short_terminal_skeleton_branches(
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

struct RidgeEvidence {
    hard_ridge: Vec<bool>,
    relaxed_ridge: Vec<bool>,
    uncertain: Vec<bool>,
    #[allow(dead_code)]
    hard_ridge_threshold: u8,
    #[allow(dead_code)]
    relaxed_ridge_threshold: u8,
    #[allow(dead_code)]
    hard_valley_threshold: u8,
}

fn gabor_ridge_evidence(gabor: &GrayImage, ridge_coherence: Option<&[f64]>) -> RidgeEvidence {
    let split = gabor_otsu_threshold(gabor);
    let (dark_sum, dark_count, light_sum, light_count) = gabor.pixels().iter().fold(
        (0_u64, 0_u64, 0_u64, 0_u64),
        |(dark_sum, dark_count, light_sum, light_count), pixel| {
            if *pixel <= split {
                (
                    dark_sum + u64::from(*pixel),
                    dark_count + 1,
                    light_sum,
                    light_count,
                )
            } else {
                (
                    dark_sum,
                    dark_count,
                    light_sum + u64::from(*pixel),
                    light_count + 1,
                )
            }
        },
    );
    let dark_mean = if dark_count == 0 {
        0.0
    } else {
        dark_sum as f64 / dark_count as f64
    };
    let light_mean = if light_count == 0 {
        255.0
    } else {
        light_sum as f64 / light_count as f64
    };
    // Use only the darkest part of the dark class as hard ridge evidence and
    // the lightest part of the light class as hard valley evidence. Everything
    // between them is deliberately censored from hard topology.
    let hard_ridge_threshold = (dark_mean + 0.35 * (f64::from(split) - dark_mean)).round() as u8;
    let hard_valley_threshold = (light_mean - 0.35 * (light_mean - f64::from(split))).round() as u8;
    let hard_ridge = gabor
        .pixels()
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            *pixel <= hard_ridge_threshold
                && ridge_coherence.is_none_or(|coherence| coherence[index] >= 0.08)
        })
        .collect::<Vec<_>>();
    let relaxed_ridge_threshold = split;
    let relaxed_ridge = gabor
        .pixels()
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            *pixel <= relaxed_ridge_threshold
                && ridge_coherence.is_none_or(|coherence| coherence[index] >= 0.04)
        })
        .collect::<Vec<_>>();
    let uncertain = gabor
        .pixels()
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            (*pixel > hard_ridge_threshold && *pixel < hard_valley_threshold)
                || (*pixel <= hard_ridge_threshold
                    && ridge_coherence.is_some_and(|coherence| coherence[index] < 0.08))
        })
        .collect::<Vec<_>>();
    RidgeEvidence {
        hard_ridge,
        relaxed_ridge,
        uncertain,
        hard_ridge_threshold,
        relaxed_ridge_threshold,
        hard_valley_threshold,
    }
}

fn gabor_otsu_threshold(gabor: &GrayImage) -> u8 {
    let mut histogram = [0_u64; 256];
    for &pixel in gabor.pixels() {
        histogram[pixel as usize] += 1;
    }
    let sample_count = gabor.pixels().len() as u64;
    if sample_count == 0 {
        return 127;
    }

    // Otsu's threshold is appropriate here because the Gabor response is
    // deliberately close to bimodal: dark ridge responses and light valleys.
    let total_sum = histogram
        .iter()
        .enumerate()
        .map(|(value, count)| value as f64 * *count as f64)
        .sum::<f64>();
    let mut background_count = 0_u64;
    let mut background_sum = 0.0;
    let mut best_variance = -1.0;
    let mut best_threshold = 127_u8;
    for threshold in 0..=254_u8 {
        let count = histogram[threshold as usize];
        background_count += count;
        background_sum += f64::from(threshold) * count as f64;
        let foreground_count = sample_count - background_count;
        if background_count == 0 || foreground_count == 0 {
            continue;
        }
        let background_mean = background_sum / background_count as f64;
        let foreground_mean = (total_sum - background_sum) / foreground_count as f64;
        let between_variance = background_count as f64
            * foreground_count as f64
            * (background_mean - foreground_mean).powi(2);
        if between_variance > best_variance {
            best_variance = between_variance;
            best_threshold = threshold;
        }
    }
    best_threshold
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

fn extract_soft_topology_events(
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

fn skeleton_course_branches(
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

fn soft_junction_events_from_relaxed_candidates(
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

fn ridge_center_candidates(
    gabor: &GrayImage,
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
    hard_ridge: &[bool],
) -> Vec<bool> {
    let width = gabor.width();
    let height = gabor.height();
    let mut centers = vec![false; width * height];
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !hard_ridge[index] || ridge_coherence[index] < 0.08 {
                continue;
            }
            let angle = ridge_orientation[index];
            let center = sample_bilinear(gabor, x as f64, y as f64);
            let normal_dx = -angle.sin();
            let normal_dy = angle.cos();
            let left = sample_bilinear(
                gabor,
                x as f64 + normal_dx * 1.5,
                y as f64 + normal_dy * 1.5,
            );
            let right = sample_bilinear(
                gabor,
                x as f64 - normal_dx * 1.5,
                y as f64 - normal_dy * 1.5,
            );
            let contrast = 0.5 * (left + right) - center;
            if center <= left + 3.0 && center <= right + 3.0 && contrast >= 2.0 {
                centers[index] = true;
            }
        }
    }
    centers
}

#[cfg(test)]
fn trace_ridges(
    gabor: &GrayImage,
    ridge_confidence: &[f64],
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
    hard_ridge: &[bool],
    ridge_threshold: u8,
) -> Vec<bool> {
    let width = gabor.width();
    let height = gabor.height();
    let darkness = absolute_ridge_strength(gabor, ridge_threshold);
    let mut seeds = Vec::new();
    for y in 2..height - 2 {
        for x in 2..width - 2 {
            let index = y * width + x;
            if !hard_ridge[index] {
                continue;
            }
            let contrast =
                ridge_center_contrast(gabor, ridge_orientation[index], x as f64, y as f64);
            let score = darkness[index] + contrast * 2.0 + ridge_coherence[index] * 10.0;
            if contrast < 3.0 {
                continue;
            }
            if ridge_seed_candidate(gabor, ridge_orientation[index], x, y) {
                seeds.push((score, x, y));
            }
        }
    }
    seeds.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    let mut mask = vec![false; width * height];
    for (_, x, y) in seeds {
        let index = y * width + x;
        if mask_near(&mask, width, height, x, y, 2) {
            continue;
        }
        mask[index] = true;
        trace_ridge_direction(
            &mut mask,
            gabor,
            ridge_confidence,
            ridge_orientation,
            ridge_coherence,
            hard_ridge,
            &darkness,
            x as f64,
            y as f64,
            1.0,
        );
        trace_ridge_direction(
            &mut mask,
            gabor,
            ridge_confidence,
            ridge_orientation,
            ridge_coherence,
            hard_ridge,
            &darkness,
            x as f64,
            y as f64,
            -1.0,
        );
    }
    mask
}

#[cfg(test)]
fn absolute_ridge_strength(gabor: &GrayImage, ridge_threshold: u8) -> Vec<f64> {
    let (background_sum, background_count) = gabor
        .pixels()
        .iter()
        .filter(|pixel| **pixel > ridge_threshold)
        .fold((0_u64, 0_u64), |(sum, count), pixel| {
            (sum + u64::from(*pixel), count + 1)
        });
    let background_level = if background_count == 0 {
        255.0
    } else {
        background_sum as f64 / background_count as f64
    };
    gabor
        .pixels()
        .iter()
        .map(|pixel| (background_level - f64::from(*pixel)).max(0.0))
        .collect()
}

#[cfg(test)]
fn ridge_seed_candidate(gabor: &GrayImage, angle: f64, x: usize, y: usize) -> bool {
    ridge_center_contrast(gabor, angle, x as f64, y as f64) >= 3.0
}

#[cfg(test)]
fn ridge_center_contrast(gabor: &GrayImage, angle: f64, x: f64, y: f64) -> f64 {
    let center = sample_bilinear(gabor, x, y);
    let normal_dx = -angle.sin();
    let normal_dy = angle.cos();
    let left = sample_bilinear(gabor, x + normal_dx * 2.0, y + normal_dy * 2.0);
    let right = sample_bilinear(gabor, x - normal_dx * 2.0, y - normal_dy * 2.0);
    (0.5 * (left + right) - center).max(0.0)
}

#[cfg(test)]
fn mask_near(
    mask: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    radius: usize,
) -> bool {
    for sample_y in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
        for sample_x in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
            if mask[sample_y * width + sample_x] {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
fn nearby_other_mask_pixel(
    mask: &[bool],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    ignored_x: usize,
    ignored_y: usize,
) -> Option<(usize, usize)> {
    for sample_y in y.saturating_sub(1)..=(y + 1).min(height - 1) {
        for sample_x in x.saturating_sub(1)..=(x + 1).min(width - 1) {
            if sample_x == ignored_x && sample_y == ignored_y {
                continue;
            }
            if mask[sample_y * width + sample_x] {
                return Some((sample_x, sample_y));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn trace_ridge_direction(
    mask: &mut [bool],
    gabor: &GrayImage,
    ridge_confidence: &[f64],
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
    hard_ridge: &[bool],
    darkness: &[f64],
    start_x: f64,
    start_y: f64,
    sign: f64,
) {
    const STEP: f64 = 1.0;
    const MAX_STEPS: usize = 48;
    let width = gabor.width();
    let height = gabor.height();
    let mut current_x = start_x;
    let mut current_y = start_y;
    let mut current_angle = ridge_orientation[start_y as usize * width + start_x as usize];
    for _ in 0..MAX_STEPS {
        let predicted_x = current_x + current_angle.cos() * STEP * sign;
        let predicted_y = current_y + current_angle.sin() * STEP * sign;
        if predicted_x < 0.0
            || predicted_y < 0.0
            || predicted_x > (width - 1) as f64
            || predicted_y > (height - 1) as f64
        {
            break;
        }
        let normal_dx = -current_angle.sin();
        let normal_dy = current_angle.cos();
        let mut best = None;
        for offset in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            let candidate_x = predicted_x + normal_dx * offset;
            let candidate_y = predicted_y + normal_dy * offset;
            let candidate_ix = candidate_x.round().clamp(0.0, (width - 1) as f64) as usize;
            let candidate_iy = candidate_y.round().clamp(0.0, (height - 1) as f64) as usize;
            let current_ix = current_x.round().clamp(0.0, (width - 1) as f64) as usize;
            let current_iy = current_y.round().clamp(0.0, (height - 1) as f64) as usize;
            if candidate_ix == current_ix && candidate_iy == current_iy {
                continue;
            }
            let index = candidate_iy * width + candidate_ix;
            let confidence = ridge_confidence[index];
            let coherence = ridge_coherence[index];
            let candidate_angle = align_axial_angle(ridge_orientation[index], current_angle);
            let angle_error = axial_angle_delta(candidate_angle, current_angle);
            let contrast = ridge_center_contrast(gabor, candidate_angle, candidate_x, candidate_y);
            let score = darkness[index] + contrast * 2.0 + confidence * 4.0 + coherence * 10.0
                - angle_error * 30.0;
            if best.is_none_or(|(_, _, _, _, current_score, _)| score > current_score) {
                best = Some((
                    candidate_x,
                    candidate_y,
                    candidate_angle,
                    index,
                    score,
                    contrast,
                ));
            }
        }
        let Some((candidate_x, candidate_y, candidate_angle, candidate_index, score, contrast)) =
            best
        else {
            break;
        };
        let strong = hard_ridge[candidate_index]
            && contrast >= 2.0
            && score >= 10.0
            && ridge_coherence[candidate_index] >= 0.03;
        if !strong {
            break;
        }
        let current_ix = current_x.round().clamp(0.0, (width - 1) as f64) as usize;
        let current_iy = current_y.round().clamp(0.0, (height - 1) as f64) as usize;
        if let Some((existing_x, existing_y)) = nearby_other_mask_pixel(
            mask,
            width,
            height,
            candidate_index % width,
            candidate_index / width,
            current_ix,
            current_iy,
        ) {
            let approach = (existing_y as f64 - current_y).atan2(existing_x as f64 - current_x);
            let existing_index = existing_y * width + existing_x;
            let tangent_error = axial_angle_delta(approach, current_angle);
            let orientation_error =
                axial_angle_delta(ridge_orientation[existing_index], current_angle);
            if tangent_error <= 30.0_f64.to_radians() && orientation_error <= 25.0_f64.to_radians()
            {
                fill_binary_line(
                    mask,
                    width,
                    height,
                    current_x,
                    current_y,
                    existing_x as f64,
                    existing_y as f64,
                );
            }
            break;
        }
        fill_binary_line(
            mask,
            width,
            height,
            current_x,
            current_y,
            candidate_x,
            candidate_y,
        );
        current_x = candidate_x;
        current_y = candidate_y;
        current_angle = candidate_angle;
    }
}

#[cfg(test)]
fn align_axial_angle(mut angle: f64, reference: f64) -> f64 {
    while angle - reference > PI / 2.0 {
        angle -= PI;
    }
    while reference - angle > PI / 2.0 {
        angle += PI;
    }
    angle
}

#[cfg(test)]
fn bridge_ridge_gaps(binary: &mut [bool], ridge_confidence: &[f64], width: usize, height: usize) {
    const MIN_GAP_DISTANCE: f64 = 2.0;
    const MAX_GAP_DISTANCE: f64 = 7.0;
    const MAX_DIRECTION_ERROR: f64 = PI / 4.0;
    const MIN_LINE_CONFIDENCE: f64 = 0.15;
    let skeleton = skeletonize_binary(binary, width, height);
    let mut endings = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !skeleton[index] || ridge_confidence[index] < 0.2 {
                continue;
            }
            let neighbors = neighbor_ring_at(&skeleton, width, x, y);
            if binary_transition_count(&neighbors) != 1 {
                continue;
            }
            let Some(direction) = topology_branch_directions(&neighbors).first().copied() else {
                continue;
            };
            endings.push((x, y, direction));
        }
    }
    let mut bridges = Vec::new();
    let mut used = vec![false; endings.len()];
    for first in 0..endings.len() {
        if used[first] {
            continue;
        }
        let (ax, ay, adir) = endings[first];
        let opposite = wrap_angle(adir + PI);
        let mut best: Option<(usize, f64)> = None;
        for second in first + 1..endings.len() {
            if used[second] {
                continue;
            }
            let (bx, by, bdir) = endings[second];
            let dx = bx as f64 - ax as f64;
            let dy = by as f64 - ay as f64;
            let distance = dx.hypot(dy);
            if !(MIN_GAP_DISTANCE..=MAX_GAP_DISTANCE).contains(&distance) {
                continue;
            }
            let direction_ab = dy.atan2(dx);
            let first_error = directional_angle_error(opposite, direction_ab);
            let second_error =
                directional_angle_error(wrap_angle(bdir + PI), wrap_angle(direction_ab + PI));
            if first_error > MAX_DIRECTION_ERROR || second_error > MAX_DIRECTION_ERROR {
                continue;
            }
            let line_confidence = topology_line_confidence(
                ridge_confidence,
                width,
                height,
                ax as f64,
                ay as f64,
                bx as f64,
                by as f64,
            );
            if line_confidence < MIN_LINE_CONFIDENCE {
                continue;
            }
            let score = first_error + second_error - line_confidence;
            if best.is_none_or(|(_, current)| score < current) {
                best = Some((second, score));
            }
        }
        if let Some((second, _)) = best {
            used[first] = true;
            used[second] = true;
            bridges.push((first, second));
        }
    }
    for (first, second) in bridges {
        let (ax, ay, _) = endings[first];
        let (bx, by, _) = endings[second];
        fill_binary_line(
            binary, width, height, ax as f64, ay as f64, bx as f64, by as f64,
        );
    }
}

#[cfg(test)]
fn topology_line_confidence(
    confidence: &[f64],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> f64 {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    if steps == 0 {
        return 0.0;
    }
    (0..=steps)
        .map(|step| {
            let fraction = step as f64 / steps as f64;
            let x = (x0 + (x1 - x0) * fraction).round() as usize;
            let y = (y0 + (y1 - y0) * fraction).round() as usize;
            confidence[y.min(height - 1) * width + x.min(width - 1)]
        })
        .fold(1.0, f64::min)
}

#[cfg(test)]
fn fill_binary_line(
    binary: &mut [bool],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    for step in 0..=steps.max(1) {
        let fraction = step as f64 / steps.max(1) as f64;
        let x = (x0 + (x1 - x0) * fraction).round() as isize;
        let y = (y0 + (y1 - y0) * fraction).round() as isize;
        if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
            continue;
        }
        binary[y as usize * width + x as usize] = true;
    }
}

#[derive(Clone, Copy)]
struct SkeletonBranch {
    direction: f64,
    length: f64,
    reaches_edge: bool,
}

fn topology_bifurcation_events(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> Vec<RidgeTopologyEvent> {
    topology_cluster_bifurcation_events(
        skeleton,
        ridge_confidence,
        ridge_confidence,
        width,
        height,
        allow_edge_branches,
    )
}

fn topology_bifurcation_analysis(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> (Vec<RidgeTopologyEvent>, Vec<TopologyJunctionRejection>) {
    let events = topology_cluster_bifurcation_events(
        skeleton,
        ridge_confidence,
        contact_confidence,
        width,
        height,
        allow_edge_branches,
    );
    let rejections =
        topology_local_junction_rejections(skeleton, contact_confidence, width, height);
    (events, rejections)
}

fn topology_cluster_bifurcation_events(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
    allow_edge_branches: bool,
) -> Vec<RidgeTopologyEvent> {
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BRANCH_LENGTH: f64 = 3.0;
    const MIN_BOUNDARY_DISTANCE: f64 = 6.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.65;
    let degrees = skeleton_degrees(skeleton, width, height);
    let mut visited = vec![false; skeleton.len()];
    let mut events = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if visited[index] || !is_bifurcation_seed(skeleton, &degrees, width, height, x, y) {
                continue;
            }
            let cluster =
                collect_junction_cluster(skeleton, &degrees, &mut visited, width, height, index);
            let Some((anchor, branch_directions, topology_support)) = best_valid_cluster_anchor(
                skeleton,
                ridge_confidence,
                width,
                height,
                &cluster,
                allow_edge_branches,
                MIN_BRANCH_LENGTH,
                MIN_TOPOLOGY_SUPPORT,
            ) else {
                continue;
            };
            let boundary_distance = topology_boundary_distance(
                contact_confidence,
                width,
                height,
                anchor % width,
                anchor / width,
                10,
            );
            let contact_support = topology_contact_support(
                contact_confidence,
                width,
                height,
                anchor % width,
                anchor / width,
                4,
            );
            if boundary_distance < MIN_BOUNDARY_DISTANCE
                || contact_confidence[anchor] < MIN_FOREGROUND_CONFIDENCE
                || contact_support < MIN_CONTACT_SUPPORT
            {
                continue;
            }
            events.push(RidgeTopologyEvent {
                kind: RidgeTopologyKind::Bifurcation,
                x: (anchor % width) as f64,
                y: (anchor / width) as f64,
                other_x: None,
                other_y: None,
                confidence: topology_support,
                boundary_distance,
                directions: branch_directions,
                gap_length: None,
            });
        }
    }
    events
}

fn topology_local_junction_rejections(
    skeleton: &[bool],
    contact_confidence: &[f64],
    width: usize,
    height: usize,
) -> Vec<TopologyJunctionRejection> {
    const MIN_TOPOLOGY_SUPPORT: f64 = 0.35;
    const MIN_BRANCH_LENGTH: f64 = 3.0;
    const MIN_BOUNDARY_DISTANCE: f64 = 6.0;
    const MIN_FOREGROUND_CONFIDENCE: f64 = 0.45;
    const MIN_CONTACT_SUPPORT: f64 = 0.65;
    let degrees = skeleton_degrees(skeleton, width, height);
    let mut rejections = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let seed = y * width + x;
            if !skeleton[seed] || degrees[seed] < 3 {
                continue;
            }
            let local_junction =
                collect_local_junction_neighborhood(skeleton, &degrees, width, height, seed, 2.0);
            let mut branches =
                trace_cluster_branches(skeleton, width, height, &local_junction, seed);
            deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
            let sustained_branches = branches
                .iter()
                .copied()
                .filter(|branch| branch.length >= MIN_BRANCH_LENGTH)
                .collect::<Vec<_>>();
            let boundary_distance =
                topology_boundary_distance(contact_confidence, width, height, x, y, 10);
            if sustained_branches.len() < 3 {
                continue;
            }
            let topology_support = branch_topology_support(&sustained_branches);
            let foreground_confidence = contact_confidence[seed];
            let contact_support =
                topology_contact_support(contact_confidence, width, height, x, y, 4);
            let reason = if topology_bifurcation_signature(&sustained_branches).is_none() {
                TopologyJunctionRejectionReason::InvalidBranchGeometry
            } else if boundary_distance < MIN_BOUNDARY_DISTANCE
                || foreground_confidence < MIN_FOREGROUND_CONFIDENCE
                || contact_support < MIN_CONTACT_SUPPORT
            {
                TopologyJunctionRejectionReason::NearBoundary
            } else if topology_support < MIN_TOPOLOGY_SUPPORT {
                TopologyJunctionRejectionReason::LowConfidence
            } else {
                continue;
            };
            rejections.push(topology_junction_rejection_from_branches(
                reason,
                seed,
                seed,
                width,
                topology_support,
                foreground_confidence,
                boundary_distance,
                &branches,
                &sustained_branches,
            ));
        }
    }
    suppress_nearby_topology_rejections(rejections, 3.0)
}

fn branch_topology_support(sustained_branches: &[SkeletonBranch]) -> f64 {
    const DIRECTION_FIT_LENGTH: f64 = 10.0;
    let mut lengths = sustained_branches
        .iter()
        .map(|branch| branch.length.min(DIRECTION_FIT_LENGTH) / DIRECTION_FIT_LENGTH)
        .collect::<Vec<_>>();
    lengths.sort_by(|left, right| right.total_cmp(left));
    lengths.iter().take(3).sum::<f64>() / 3.0
}

fn collect_local_junction_neighborhood(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
    seed: usize,
    radius: f64,
) -> Vec<usize> {
    let seed_x = (seed % width) as f64;
    let seed_y = (seed / width) as f64;
    let mut visited = vec![false; skeleton.len()];
    let mut queue = VecDeque::from([seed]);
    let mut cluster = Vec::new();
    visited[seed] = true;
    while let Some(index) = queue.pop_front() {
        cluster.push(index);
        let x = index % width;
        let y = index / width;
        for neighbor in neighbor_indexes(width, height, x, y) {
            if visited[neighbor] || !skeleton[neighbor] || degrees[neighbor] < 2 {
                continue;
            }
            let dx = (neighbor % width) as f64 - seed_x;
            let dy = (neighbor / width) as f64 - seed_y;
            if dx.hypot(dy) > radius {
                continue;
            }
            visited[neighbor] = true;
            queue.push_back(neighbor);
        }
    }
    cluster
}

fn topology_junction_rejection_from_branches(
    reason: TopologyJunctionRejectionReason,
    seed: usize,
    anchor: usize,
    width: usize,
    confidence: f64,
    foreground_confidence: f64,
    boundary_distance: f64,
    branches: &[SkeletonBranch],
    sustained_branches: &[SkeletonBranch],
) -> TopologyJunctionRejection {
    TopologyJunctionRejection {
        reason,
        seed_x: (seed % width) as f64,
        seed_y: (seed / width) as f64,
        x: (anchor % width) as f64,
        y: (anchor / width) as f64,
        confidence,
        foreground_confidence,
        boundary_distance,
        raw_branch_count: branches.len(),
        sustained_branch_count: sustained_branches.len(),
        raw_branch_lengths: branches.iter().map(|branch| branch.length).collect(),
        sustained_branch_lengths: sustained_branches
            .iter()
            .map(|branch| branch.length)
            .collect(),
        raw_branch_directions: branches.iter().map(|branch| branch.direction).collect(),
        sustained_branch_directions: sustained_branches
            .iter()
            .map(|branch| branch.direction)
            .collect(),
    }
}

fn suppress_nearby_topology_rejections(
    mut rejections: Vec<TopologyJunctionRejection>,
    radius: f64,
) -> Vec<TopologyJunctionRejection> {
    rejections.sort_by(|left, right| {
        right
            .sustained_branch_count
            .cmp(&left.sustained_branch_count)
            .then_with(|| right.raw_branch_count.cmp(&left.raw_branch_count))
            .then_with(|| right.confidence.total_cmp(&left.confidence))
            .then_with(|| {
                rejection_branch_length_sum(right).total_cmp(&rejection_branch_length_sum(left))
            })
    });
    let mut retained: Vec<TopologyJunctionRejection> = Vec::new();
    for rejection in rejections {
        if retained.iter().any(|other| {
            (other.seed_x - rejection.seed_x).hypot(other.seed_y - rejection.seed_y) <= radius
        }) {
            continue;
        }
        retained.push(rejection);
    }
    retained.sort_by(|left, right| {
        left.seed_y
            .total_cmp(&right.seed_y)
            .then_with(|| left.seed_x.total_cmp(&right.seed_x))
    });
    retained
}

fn rejection_branch_length_sum(rejection: &TopologyJunctionRejection) -> f64 {
    rejection.sustained_branch_lengths.iter().sum()
}

fn topology_bifurcation_signature(branches: &[SkeletonBranch]) -> Option<Vec<f64>> {
    if branches.len() < 3 {
        return None;
    }
    // A fingerprint bifurcation is commonly asymmetric: one child continues
    // the trunk while the other peels away. Requiring both children to turn
    // substantially rejects precisely that common shape.
    const MIN_DIVERGING_DEFLECTION: f64 = 12.0_f64.to_radians();
    const MAX_CHILD_DEFLECTION: f64 = 110.0_f64.to_radians();
    const MIN_SPLIT_ANGLE: f64 = 12.0_f64.to_radians();
    const MAX_SPLIT_ANGLE: f64 = 140.0_f64.to_radians();
    let mut best = None;
    let mut best_score = f64::INFINITY;
    for trunk in 0..branches.len() {
        for first_child in 0..branches.len() {
            if first_child == trunk {
                continue;
            }
            for second_child in first_child + 1..branches.len() {
                if second_child == trunk {
                    continue;
                }
                let opposite = wrap_angle(branches[trunk].direction + PI);
                let first_deflection =
                    directional_angle_error(opposite, branches[first_child].direction);
                let second_deflection =
                    directional_angle_error(opposite, branches[second_child].direction);
                let split = directional_angle_error(
                    branches[first_child].direction,
                    branches[second_child].direction,
                );
                if first_deflection.max(second_deflection) < MIN_DIVERGING_DEFLECTION
                    || first_deflection > MAX_CHILD_DEFLECTION
                    || second_deflection > MAX_CHILD_DEFLECTION
                    || !(MIN_SPLIT_ANGLE..=MAX_SPLIT_ANGLE).contains(&split)
                {
                    continue;
                }
                // Prefer a clear trunk continuation plus a sustained diverging
                // child, without requiring the split to be symmetric.
                let score = first_deflection.min(second_deflection)
                    + 0.25 * first_deflection.max(second_deflection);
                if score < best_score {
                    best_score = score;
                    best = Some(vec![
                        branches[trunk].direction,
                        branches[first_child].direction,
                        branches[second_child].direction,
                    ]);
                }
            }
        }
    }
    best
}

fn deduplicate_branch_directions(branches: &mut Vec<SkeletonBranch>, tolerance: f64) {
    let mut unique: Vec<SkeletonBranch> = Vec::new();
    for branch in branches.drain(..) {
        if let Some(existing) = unique.iter_mut().find(|existing| {
            directional_angle_error(existing.direction, branch.direction) <= tolerance
        }) {
            if branch.length > existing.length {
                *existing = branch;
            }
        } else {
            unique.push(branch);
        }
    }
    *branches = unique;
}

fn is_bifurcation_seed(
    skeleton: &[bool],
    degrees: &[usize],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> bool {
    let index = y * width + x;
    if !skeleton[index] {
        return false;
    }
    if degrees[index] >= 3 {
        return true;
    }
    if degrees[index] != 2 {
        return false;
    }
    neighbor_indexes(width, height, x, y)
        .into_iter()
        .any(|neighbor| skeleton[neighbor] && degrees[neighbor] >= 3)
}

fn collect_junction_cluster(
    skeleton: &[bool],
    degrees: &[usize],
    visited: &mut [bool],
    width: usize,
    height: usize,
    seed: usize,
) -> Vec<usize> {
    let mut queue = VecDeque::from([seed]);
    let mut cluster = Vec::new();
    visited[seed] = true;
    while let Some(index) = queue.pop_front() {
        cluster.push(index);
        let x = index % width;
        let y = index / width;
        for neighbor in neighbor_indexes(width, height, x, y) {
            if visited[neighbor] || !skeleton[neighbor] {
                continue;
            }
            if degrees[neighbor] < 2 {
                continue;
            }
            if degrees[neighbor] >= 3
                || (degrees[neighbor] == 2
                    && neighbor_indexes(width, height, neighbor % width, neighbor / width)
                        .into_iter()
                        .any(|adjacent| skeleton[adjacent] && degrees[adjacent] >= 3))
            {
                visited[neighbor] = true;
                queue.push_back(neighbor);
            }
        }
    }
    cluster
}

fn best_valid_cluster_anchor(
    skeleton: &[bool],
    ridge_confidence: &[f64],
    width: usize,
    height: usize,
    cluster: &[usize],
    allow_edge_branches: bool,
    min_branch_length: f64,
    min_topology_support: f64,
) -> Option<(usize, Vec<f64>, f64)> {
    let extended = cluster_is_extended(cluster, width);
    let centroid_candidates = cluster_anchor_candidates(cluster, ridge_confidence, width, false);
    for anchor in centroid_candidates {
        if let Some(candidate) = valid_cluster_anchor(
            skeleton,
            width,
            height,
            cluster,
            anchor,
            allow_edge_branches,
            min_branch_length,
            min_topology_support,
        ) {
            let boundary_distance = topology_boundary_distance(
                ridge_confidence,
                width,
                height,
                anchor % width,
                anchor / width,
                10,
            );
            if !extended || boundary_distance >= 2.0 {
                return Some(candidate);
            }
            break;
        }
    }
    if !extended {
        return None;
    }
    cluster_anchor_candidates(cluster, ridge_confidence, width, true)
        .into_iter()
        .find_map(|anchor| {
            valid_cluster_anchor(
                skeleton,
                width,
                height,
                cluster,
                anchor,
                allow_edge_branches,
                min_branch_length,
                min_topology_support,
            )
        })
}

fn valid_cluster_anchor(
    skeleton: &[bool],
    width: usize,
    height: usize,
    cluster: &[usize],
    anchor: usize,
    allow_edge_branches: bool,
    min_branch_length: f64,
    min_topology_support: f64,
) -> Option<(usize, Vec<f64>, f64)> {
    let mut branches = trace_cluster_branches(skeleton, width, height, cluster, anchor);
    deduplicate_branch_directions(&mut branches, 15.0_f64.to_radians());
    let sustained_branches = branches
        .iter()
        .copied()
        .filter(|branch| {
            branch.length >= min_branch_length || (allow_edge_branches && branch.reaches_edge)
        })
        .collect::<Vec<_>>();
    if sustained_branches.len() < 3 {
        return None;
    }
    let branch_directions = topology_bifurcation_signature(&sustained_branches)?;
    let topology_support = branch_topology_support(&sustained_branches);
    (topology_support >= min_topology_support).then_some((
        anchor,
        branch_directions,
        topology_support,
    ))
}

fn cluster_anchor_candidates(
    cluster: &[usize],
    ridge_confidence: &[f64],
    width: usize,
    confidence_first: bool,
) -> Vec<usize> {
    let center_x = cluster
        .iter()
        .map(|index| (index % width) as f64)
        .sum::<f64>()
        / cluster.len() as f64;
    let center_y = cluster
        .iter()
        .map(|index| (index / width) as f64)
        .sum::<f64>()
        / cluster.len() as f64;
    let mut candidates = cluster.to_vec();
    if confidence_first {
        candidates.sort_by(|left, right| {
            ridge_confidence[*right]
                .total_cmp(&ridge_confidence[*left])
                .then_with(|| {
                    let left_dx = (*left % width) as f64 - center_x;
                    let left_dy = (*left / width) as f64 - center_y;
                    let right_dx = (*right % width) as f64 - center_x;
                    let right_dy = (*right / width) as f64 - center_y;
                    left_dx.hypot(left_dy).total_cmp(&right_dx.hypot(right_dy))
                })
        });
    } else {
        candidates.sort_by(|left, right| {
            let left_dx = (*left % width) as f64 - center_x;
            let left_dy = (*left / width) as f64 - center_y;
            let right_dx = (*right % width) as f64 - center_x;
            let right_dy = (*right / width) as f64 - center_y;
            left_dx
                .hypot(left_dy)
                .total_cmp(&right_dx.hypot(right_dy))
                .then_with(|| ridge_confidence[*right].total_cmp(&ridge_confidence[*left]))
        });
    }
    candidates
}

fn cluster_is_extended(cluster: &[usize], width: usize) -> bool {
    let min_x = cluster.iter().map(|index| index % width).min().unwrap_or(0);
    let max_x = cluster.iter().map(|index| index % width).max().unwrap_or(0);
    let min_y = cluster.iter().map(|index| index / width).min().unwrap_or(0);
    let max_y = cluster.iter().map(|index| index / width).max().unwrap_or(0);
    let span_x = max_x.saturating_sub(min_x);
    let span_y = max_y.saturating_sub(min_y);
    cluster.len() >= 24 || span_x.max(span_y) >= 18
}

fn trace_cluster_branches(
    skeleton: &[bool],
    width: usize,
    height: usize,
    cluster: &[usize],
    anchor: usize,
) -> Vec<SkeletonBranch> {
    let mut in_cluster = vec![false; skeleton.len()];
    for index in cluster {
        in_cluster[*index] = true;
    }
    let mut seen_starts = vec![false; skeleton.len()];
    let mut branches = Vec::new();
    for index in cluster {
        let x = index % width;
        let y = index / width;
        for neighbor in neighbor_indexes(width, height, x, y) {
            if !skeleton[neighbor] || in_cluster[neighbor] || seen_starts[neighbor] {
                continue;
            }
            seen_starts[neighbor] = true;
            if let Some(branch) = trace_branch_from_cluster(
                skeleton,
                width,
                height,
                &in_cluster,
                anchor,
                *index,
                neighbor,
            ) {
                branches.push(branch);
            }
        }
    }
    branches.sort_by(|left, right| right.length.total_cmp(&left.length));
    branches
}

fn trace_branch_from_cluster(
    skeleton: &[bool],
    width: usize,
    height: usize,
    in_cluster: &[bool],
    anchor: usize,
    cluster_index: usize,
    start: usize,
) -> Option<SkeletonBranch> {
    let anchor_x = (anchor % width) as f64;
    let anchor_y = (anchor / width) as f64;
    let mut previous = cluster_index;
    let mut current = start;
    let mut length = pixel_step_length(cluster_index, start, width);
    let mut samples = vec![start];
    let mut guard = 0;
    while guard < 64 {
        guard += 1;
        let x = current % width;
        let y = current / width;
        let next_candidates: Vec<_> = neighbor_indexes(width, height, x, y)
            .into_iter()
            .filter(|neighbor| {
                skeleton[*neighbor]
                    && *neighbor != previous
                    && !in_cluster[*neighbor]
                    && !samples.contains(neighbor)
            })
            .collect();
        if next_candidates.is_empty() {
            break;
        }
        let incoming_x = (current % width) as f64 - (previous % width) as f64;
        let incoming_y = (current / width) as f64 - (previous / width) as f64;
        let next = next_candidates.into_iter().max_by(|left, right| {
            let continuation = |candidate: usize| {
                let dx = (candidate % width) as f64 - (current % width) as f64;
                let dy = (candidate / width) as f64 - (current / width) as f64;
                (incoming_x * dx + incoming_y * dy) / (incoming_x.hypot(incoming_y) * dx.hypot(dy))
            };
            continuation(*left).total_cmp(&continuation(*right))
        })?;
        let next_dx = (next % width) as f64 - (current % width) as f64;
        let next_dy = (next / width) as f64 - (current / width) as f64;
        let continuation = (incoming_x * next_dx + incoming_y * next_dy)
            / (incoming_x.hypot(incoming_y) * next_dx.hypot(next_dy));
        if continuation < 75.0_f64.to_radians().cos() {
            break;
        }
        previous = current;
        current = next;
        length += pixel_step_length(previous, current, width);
        samples.push(current);
    }
    // Estimate course beyond the noisy pixels immediately surrounding a
    // thinned junction. Eight pixels is long enough to reveal a genuine split
    // in these 64x80 sensor frames while remaining local to the event.
    let sample = samples[samples.len().min(9).saturating_sub(1)];
    let direction = ((sample / width) as f64 - anchor_y).atan2((sample % width) as f64 - anchor_x);
    let current_x = current % width;
    let current_y = current / width;
    let reaches_edge =
        current_x <= 1 || current_y <= 1 || current_x + 2 >= width || current_y + 2 >= height;
    Some(SkeletonBranch {
        direction,
        length,
        reaches_edge,
    })
}

fn skeleton_degrees(skeleton: &[bool], width: usize, height: usize) -> Vec<usize> {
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

fn neighbor_indexes(width: usize, height: usize, x: usize, y: usize) -> Vec<usize> {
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

fn pixel_step_length(first: usize, second: usize, width: usize) -> f64 {
    let first_x = (first % width) as f64;
    let first_y = (first / width) as f64;
    let second_x = (second % width) as f64;
    let second_y = (second / width) as f64;
    (second_x - first_x).hypot(second_y - first_y)
}

#[cfg(test)]
fn topology_branch_directions(neighbors: &[bool; 8]) -> Vec<f64> {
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

fn topology_boundary_distance(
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

fn topology_contact_support(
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

fn wrap_angle(angle: f64) -> f64 {
    angle.rem_euclid(2.0 * PI)
}

fn directional_angle_error(first: f64, second: f64) -> f64 {
    let delta = (wrap_angle(first) - wrap_angle(second)).abs();
    delta.min(2.0 * PI - delta)
}

fn band_centers_of_darkness(normalized: &[f64]) -> Vec<f64> {
    (0..5)
        .map(|band| {
            let x_start = band * PATCH_SIDE / 5;
            let x_end = ((band + 1) * PATCH_SIDE / 5).min(PATCH_SIDE);
            let mut weighted_sum = 0.0;
            let mut total = 0.0;
            for y in 0..PATCH_SIDE {
                for x in x_start..x_end {
                    let darkness = (-normalized[y * PATCH_SIDE + x]).max(0.0);
                    weighted_sum += darkness * y as f64;
                    total += darkness;
                }
            }
            if total <= 1.0e-9 {
                0.0
            } else {
                weighted_sum / total / (PATCH_SIDE - 1) as f64
            }
        })
        .collect()
}

fn band_darkness_spreads(normalized: &[f64], centers: &[f64]) -> Vec<f64> {
    (0..5)
        .map(|band| {
            let x_start = band * PATCH_SIDE / 5;
            let x_end = ((band + 1) * PATCH_SIDE / 5).min(PATCH_SIDE);
            let center = centers[band] * (PATCH_SIDE - 1) as f64;
            let mut variance = 0.0;
            let mut total = 0.0;
            for y in 0..PATCH_SIDE {
                for x in x_start..x_end {
                    let darkness = (-normalized[y * PATCH_SIDE + x]).max(0.0);
                    variance += darkness * (y as f64 - center).powi(2);
                    total += darkness;
                }
            }
            if total <= 1.0e-9 {
                0.0
            } else {
                (variance / total).sqrt() / PATCH_RADIUS as f64
            }
        })
        .collect()
}

fn band_crossing_counts(binary: &[bool]) -> Vec<f64> {
    (0..5)
        .map(|band| {
            let x_start = band * PATCH_SIDE / 5;
            let x_end = ((band + 1) * PATCH_SIDE / 5).min(PATCH_SIDE);
            let mut total = 0.0;
            let mut columns = 0.0;
            for x in x_start..x_end {
                let mut transitions = 0_usize;
                for y in 1..PATCH_SIDE {
                    if binary[y * PATCH_SIDE + x] != binary[(y - 1) * PATCH_SIDE + x] {
                        transitions += 1;
                    }
                }
                total += transitions as f64 / 2.0;
                columns += 1.0;
            }
            if columns == 0.0 { 0.0 } else { total / columns }
        })
        .collect()
}

fn band_center_curvatures(centers: &[f64]) -> Vec<f64> {
    (0..centers.len())
        .map(|index| {
            let left = centers[index.saturating_sub(1)];
            let center = centers[index];
            let right = centers[(index + 1).min(centers.len() - 1)];
            (left - 2.0 * center + right) * 0.5
        })
        .collect()
}

fn ridge_spacing_stats(row_darkness: &[f64]) -> Vec<f64> {
    let mut peaks = Vec::new();
    for index in 1..row_darkness.len() - 1 {
        if row_darkness[index] >= row_darkness[index - 1]
            && row_darkness[index] >= row_darkness[index + 1]
            && row_darkness[index] > 0.05
        {
            peaks.push(index as f64);
        }
    }
    if peaks.len() < 2 {
        return vec![0.0, 0.0, 0.0];
    }
    let spacings: Vec<_> = peaks
        .windows(2)
        .map(|window| window[1] - window[0])
        .collect();
    let mean = spacings.iter().sum::<f64>() / spacings.len() as f64;
    let minimum = spacings.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = spacings.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    vec![
        mean / PATCH_SIDE as f64,
        minimum / PATCH_SIDE as f64,
        maximum / PATCH_SIDE as f64,
    ]
}

fn skeletonize_patch(binary: &[bool]) -> Vec<bool> {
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

fn skeletonize_binary(binary: &[bool], width: usize, height: usize) -> Vec<bool> {
    let mut skeleton = binary.to_vec();
    loop {
        let removed_step1 = thinning_pass_binary(&mut skeleton, width, height, true);
        let removed_step2 = thinning_pass_binary(&mut skeleton, width, height, false);
        if removed_step1 + removed_step2 == 0 {
            break;
        }
    }
    skeleton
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

fn neighbor_ring_at(binary: &[bool], width: usize, x: usize, y: usize) -> [bool; 8] {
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

fn binary_transition_count(neighbors: &[bool; 8]) -> usize {
    neighbors
        .iter()
        .zip(neighbors.iter().cycle().skip(1))
        .take(8)
        .filter(|(first, second)| !**first && **second)
        .count()
}

fn skeleton_minutiae_sectors(skeleton: &[bool]) -> (Vec<f64>, Vec<f64>) {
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

fn canonical_descriptor(
    image: &GrayImage,
    x: usize,
    y: usize,
    angle: f64,
    mode: DescriptorMode,
) -> (BinaryDescriptor, f64) {
    let first_patch = sample_oriented_patch(image, x, y, angle);
    let second_patch = sample_oriented_patch(image, x, y, angle + PI);
    let first = descriptor_from_patch(&first_patch, mode);
    let second = descriptor_from_patch(&second_patch, mode);
    match first.0.cmp(&second.0) {
        Ordering::Less | Ordering::Equal => first,
        Ordering::Greater => second,
    }
}

fn spectral_descriptor_from_patch(values: &[f64]) -> Vec<f64> {
    let (normalized, _) = normalized_patch(values);
    let mut windowed = Vec::with_capacity(PATCH_SIDE * PATCH_SIDE);
    for y in 0..PATCH_SIDE {
        let window_y = 0.5 - 0.5 * (2.0 * PI * y as f64 / (PATCH_SIDE - 1) as f64).cos();
        for x in 0..PATCH_SIDE {
            let window_x = 0.5 - 0.5 * (2.0 * PI * x as f64 / (PATCH_SIDE - 1) as f64).cos();
            windowed.push(normalized[y * PATCH_SIDE + x] * window_x * window_y);
        }
    }

    let mut descriptor = Vec::with_capacity(SPECTRAL_COEFFICIENTS.pow(2) - 1);
    for vertical_frequency in 0..SPECTRAL_COEFFICIENTS {
        let vertical_scale = if vertical_frequency == 0 {
            (1.0 / PATCH_SIDE as f64).sqrt()
        } else {
            (2.0 / PATCH_SIDE as f64).sqrt()
        };
        for horizontal_frequency in 0..SPECTRAL_COEFFICIENTS {
            if horizontal_frequency == 0 && vertical_frequency == 0 {
                continue;
            }
            let horizontal_scale = if horizontal_frequency == 0 {
                (1.0 / PATCH_SIDE as f64).sqrt()
            } else {
                (2.0 / PATCH_SIDE as f64).sqrt()
            };
            let mut total = 0.0;
            for y in 0..PATCH_SIDE {
                let row = y * PATCH_SIDE;
                let vertical_basis = (PI * (2 * y + 1) as f64 * vertical_frequency as f64
                    / (2.0 * PATCH_SIDE as f64))
                    .cos();
                for x in 0..PATCH_SIDE {
                    let horizontal_basis = (PI * (2 * x + 1) as f64 * horizontal_frequency as f64
                        / (2.0 * PATCH_SIDE as f64))
                        .cos();
                    total += windowed[row + x] * horizontal_basis * vertical_basis;
                }
            }
            descriptor.push((horizontal_scale * vertical_scale * total).abs().ln_1p());
        }
    }
    let norm = descriptor
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if norm <= 1.0e-9 {
        descriptor.fill(0.0);
    } else {
        for value in &mut descriptor {
            *value /= norm;
        }
    }
    descriptor
}

fn append_context_descriptors(features: &mut [Feature]) {
    let contexts: Vec<_> = features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            let first = context_descriptor_for_angle(features, index, feature.angle);
            let second = context_descriptor_for_angle(features, index, feature.angle + PI);
            first.min(second)
        })
        .collect();
    for (feature, context) in features.iter_mut().zip(contexts) {
        feature.descriptor.append(&context);
    }
}

fn context_descriptor_for_angle(
    features: &[Feature],
    index: usize,
    base_angle: f64,
) -> BinaryDescriptor {
    let feature = &features[index];
    let mut occupancy = [0_u8; 24];
    let mut strong = [0_u8; 24];
    let mut orientation = [0_u8; 16];
    let mut neighbors: Vec<_> = features
        .iter()
        .enumerate()
        .filter_map(|(other_index, other)| {
            if other_index == index {
                return None;
            }
            let dx = other.x as f64 - feature.x as f64;
            let dy = other.y as f64 - feature.y as f64;
            let distance = dx.hypot(dy);
            (4.0..=40.0)
                .contains(&distance)
                .then_some((distance, dx, dy, other))
        })
        .collect();
    neighbors.sort_by(|left, right| left.0.total_cmp(&right.0));

    for (distance, dx, dy, other) in neighbors.into_iter().take(10) {
        let ring = if distance <= 13.0 {
            0
        } else if distance <= 26.0 {
            1
        } else {
            2
        };
        let theta = (dy.atan2(dx) - base_angle).rem_euclid(2.0 * PI);
        let sector = ((theta * 8.0 / (2.0 * PI)) as usize).min(7);
        occupancy[ring * 8 + sector] = 1;
        if other.response >= feature.response * 0.75 {
            strong[ring * 8 + sector] = 1;
        }
        let delta = axial_angle_delta(other.angle, feature.angle);
        let orientation_bin = ((delta * 4.0 / (PI / 2.0)) as usize).min(3);
        let slot = (ring % 2) * 8 + sector;
        orientation[slot] = orientation[slot].max((orientation_bin + 1) as u8);
    }

    let mut bits = Vec::with_capacity(80);
    bits.extend(occupancy.into_iter().map(|value| value != 0));
    bits.extend(strong.into_iter().map(|value| value != 0));
    for value in orientation {
        bits.push(value & 1 != 0);
        bits.push(value & 2 != 0);
    }
    BinaryDescriptor::from_bits(&bits[..80])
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
            },
            SkeletonBranch {
                direction: 135.0_f64.to_radians(),
                length: 6.0,
                reaches_edge: false,
            },
            SkeletonBranch {
                direction: 45.0_f64.to_radians(),
                length: 6.0,
                reaches_edge: false,
            },
        ];
        let asymmetric_split = [
            SkeletonBranch {
                direction: 180.0_f64.to_radians(),
                length: 8.0,
                reaches_edge: false,
            },
            SkeletonBranch {
                direction: 0.0_f64.to_radians(),
                length: 8.0,
                reaches_edge: false,
            },
            SkeletonBranch {
                direction: -45.0_f64.to_radians(),
                length: 6.0,
                reaches_edge: false,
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
