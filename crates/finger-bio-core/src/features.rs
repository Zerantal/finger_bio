//! Rotation-aware keypoint and local descriptor extraction.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::cmp::Ordering;
use std::error::Error;
use std::f64::consts::PI;
use std::fmt;
use std::sync::OnceLock;

use crate::GrayImage;
use crate::preprocess::{
    PreprocessError, apply_confidence, foreground_confidence, gabor_bank_default,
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
            foreground: ForegroundConfig::default(),
        }
    }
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
    let confidence = if config.foreground.enabled && config.foreground.ridge_filter {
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
    let foreground = confidence.unit_image();
    let foreground_coverage =
        confidence.values().iter().sum::<f64>() / confidence.values().len() as f64;
    let normalized_source = local_standardize_default(image);
    let normalized = apply_confidence(&normalized_source, &confidence);
    let gabor = gabor_bank_default(image)?;
    let gabor_masked = apply_confidence(&gabor, &confidence);
    let orientation = orientation_and_coherence_default(&normalized_source);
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
}
