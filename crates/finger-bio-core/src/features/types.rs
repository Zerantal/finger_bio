use std::error::Error;
use std::fmt;

use crate::preprocess::PreprocessError;
use crate::{GrayImage, RidgeMap};

/// Fixed nearest-neighbour scale applied before topology thinning.
pub const DEFAULT_TOPOLOGY_THINNING_SCALE: usize = 4;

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
    pub topology_thinning: TopologyThinningAlgorithm,
    pub topology_thinning_scale: usize,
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
            topology_thinning: TopologyThinningAlgorithm::GuoHall,
            topology_thinning_scale: DEFAULT_TOPOLOGY_THINNING_SCALE,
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

/// Binary thinning algorithm used to reduce hard ridge bands to graph courses.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TopologyThinningAlgorithm {
    /// Zhang-Suen thinning, retained for compatibility and comparisons.
    ZhangSuen,
    /// Guo-Hall thinning. Exposed for diagnostics and comparison against
    /// Zhang-Suen on difficult near-boundary and junction cases.
    #[default]
    GuoHall,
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
    pub(super) fn from_bits(bits: &[bool]) -> Self {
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

    pub(super) fn append(&mut self, other: &Self) {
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
    /// Degree-3 junction where at least one arm is too short to trust as hard
    /// bifurcation evidence. Retained as provisional topology that may be
    /// promoted later if corroborated by another frame or supporting signal.
    Spur,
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
    pub binary_cleaned: GrayImage,
    pub uncertainty: GrayImage,
    pub raw_skeleton: GrayImage,
    pub raw_skeleton_high_res: GrayImage,
    pub skeleton: GrayImage,
    pub effective_adjacency_edges: Vec<(usize, usize)>,
    pub effective_adjacency_edges_high_res: Vec<(usize, usize)>,
    pub ridge_map: RidgeMap,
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
    pub topology_binary_cleaned: GrayImage,
    pub topology_uncertainty: GrayImage,
    pub topology_raw_skeleton: GrayImage,
    pub topology_raw_skeleton_high_res: GrayImage,
    pub topology_skeleton: GrayImage,
    pub topology_effective_adjacency_edges: Vec<(usize, usize)>,
    pub topology_effective_adjacency_edges_high_res: Vec<(usize, usize)>,
    pub topology_ridge_map: RidgeMap,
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
