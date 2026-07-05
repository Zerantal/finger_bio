//! Shared frame stitching pipeline for real and simulated patches.

use std::fs;
use std::path::{Path, PathBuf};

use crate::common::AppResult;
use clap::Args;
use serde::{Deserialize, Serialize};

use finger_bio_core::{EdgeAcceptanceConfig, EdgeMeasurementConfig, MatchConfig};

#[derive(Clone, Debug, Args)]
pub struct DefaultStitchConfigArgs {
    /// Optional path to write the default TOML. Prints to stdout when omitted.
    #[arg(long)]
    output: Option<PathBuf>,
}

pub fn run_default_config_command(arguments: &DefaultStitchConfigArgs) -> AppResult<()> {
    if let Some(output) = &arguments.output {
        fs::write(output, default_config_toml())?;
        println!("wrote {}", output.display());
    } else {
        print!("{}", default_config_toml());
    }
    Ok(())
}

/// Configuration for the frame stitching pipeline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StitchParams {
    /// Edge measurement thresholds
    #[serde(default)]
    pub measurement: MeasurementParams,
    /// Edge acceptance thresholds
    #[serde(default)]
    pub acceptance: AcceptanceParams,
}

/// Edge measurement parameters
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MeasurementParams {
    pub min_inliers: usize,
    pub min_correlation: f64,
    pub min_geometry: f64,
    pub min_neighbor: f64,
    pub min_spread: f64,
    pub ransac_error: f64,
    pub max_hamming: f64,
    pub max_residual: f64,
    pub expansion_min_inliers: usize,
    pub expansion_max_hamming: f64,
    pub expansion_max_spectral: f64,
    pub expansion_max_residual: f64,
    pub expansion_min_spread: f64,
    pub expansion_min_geometry: f64,
    pub expansion_min_neighbor: f64,
    pub relaxed_min_inliers: usize,
    pub relaxed_max_hamming: f64,
    pub relaxed_max_residual: f64,
    pub relaxed_min_overlap_ratio: f64,
    pub relaxed_min_correlation: f64,
    pub relaxed_min_geometry: f64,
    pub relaxed_min_neighbor: f64,
    pub relaxed_min_pixels: usize,
    pub spectral_weight: f64,
    pub spectral_max_distance: f64,
    pub ncc_step: usize,
    pub ncc_min_pixels: usize,
    pub ncc_weight: f64,
    pub max_orientation_rms_degrees: f64,
    pub max_pair_distance_rms: f64,
    pub corroboration_max_orientation_rms_degrees: f64,
    pub corroboration_max_pair_distance_rms: f64,
}

/// Edge acceptance parameters
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcceptanceParams {
    pub base_min_inliers: usize,
    pub base_min_correlation: f64,
    pub min_geometry: f64,
    pub min_neighbor: f64,
    pub cycle_confirm: bool,
    pub cycle_min_inliers: usize,
    pub cycle_min_geometry: f64,
    pub cycle_min_neighbor: f64,
    pub cycle_angle_error_degrees: f64,
    pub cycle_translation_error: f64,
    pub promote_provisional: bool,
    pub promote_min_inliers: usize,
    pub promote_min_correlation: f64,
    pub promote_min_spread: f64,
    pub promote_min_geometry: f64,
    pub promote_min_neighbor: f64,
    pub promote_angle_error_degrees: f64,
    pub promote_translation_error: f64,
    pub expand_components: bool,
    pub expand_min_support: usize,
    pub expand_min_inliers: usize,
    pub expand_strong_inliers: usize,
    pub expand_min_strong_support: usize,
    pub expand_min_spread: f64,
    pub expand_max_hamming: f64,
    pub expand_max_spectral: f64,
    pub expand_min_geometry: f64,
    pub expand_min_neighbor: f64,
    pub expand_min_correlation: f64,
    pub expand_max_residual: f64,
    pub expand_angle_error_degrees: f64,
    pub expand_translation_error: f64,
    pub expand_spectral_weight: f64,
    pub ncc_min_pixels: usize,
    pub expand_relaxed_min_support: usize,
    pub expand_relaxed_max_hamming: f64,
    pub expand_relaxed_min_overlap_ratio: f64,
    pub expand_relaxed_min_geometry: f64,
    pub expand_relaxed_min_neighbor: f64,
    pub expand_cluster_max_residual: f64,
}

impl Default for MeasurementParams {
    fn default() -> Self {
        let config = EdgeMeasurementConfig::default();
        Self {
            min_inliers: config.min_inliers,
            min_correlation: config.min_correlation,
            min_geometry: config.min_geometry,
            min_neighbor: config.min_neighbor,
            min_spread: config.min_spread,
            ransac_error: config.ransac_error,
            max_hamming: config.max_hamming,
            max_residual: config.max_residual,
            expansion_min_inliers: config.expansion_min_inliers,
            expansion_max_hamming: config.expansion_max_hamming,
            expansion_max_spectral: config.expansion_max_spectral,
            expansion_max_residual: config.expansion_max_residual,
            expansion_min_spread: config.expansion_min_spread,
            expansion_min_geometry: config.expansion_min_geometry,
            expansion_min_neighbor: config.expansion_min_neighbor,
            relaxed_min_inliers: config.relaxed_min_inliers,
            relaxed_max_hamming: config.relaxed_max_hamming,
            relaxed_max_residual: config.relaxed_max_residual,
            relaxed_min_overlap_ratio: config.relaxed_min_overlap_ratio,
            relaxed_min_correlation: config.relaxed_min_correlation,
            relaxed_min_geometry: config.relaxed_min_geometry,
            relaxed_min_neighbor: config.relaxed_min_neighbor,
            relaxed_min_pixels: config.relaxed_min_pixels,
            spectral_weight: 20.0,
            spectral_max_distance: 0.8,
            ncc_step: config.ncc_step,
            ncc_min_pixels: config.ncc_min_pixels,
            ncc_weight: config.ncc_weight,
            max_orientation_rms_degrees: config.max_orientation_rms_degrees,
            max_pair_distance_rms: config.max_pair_distance_rms,
            corroboration_max_orientation_rms_degrees: config
                .corroboration_max_orientation_rms_degrees,
            corroboration_max_pair_distance_rms: config.corroboration_max_pair_distance_rms,
        }
    }
}

impl Default for AcceptanceParams {
    fn default() -> Self {
        let config = EdgeAcceptanceConfig::default();
        Self {
            base_min_inliers: config.base_min_inliers,
            base_min_correlation: config.base_min_correlation,
            min_geometry: config.min_geometry,
            min_neighbor: config.min_neighbor,
            cycle_confirm: config.cycle_confirm,
            cycle_min_inliers: config.cycle_min_inliers,
            cycle_min_geometry: config.cycle_min_geometry,
            cycle_min_neighbor: config.cycle_min_neighbor,
            cycle_angle_error_degrees: config.cycle_angle_error_degrees,
            cycle_translation_error: config.cycle_translation_error,
            promote_provisional: config.promote_provisional,
            promote_min_inliers: config.promote_min_inliers,
            promote_min_correlation: config.promote_min_correlation,
            promote_min_spread: config.promote_min_spread,
            promote_min_geometry: config.promote_min_geometry,
            promote_min_neighbor: config.promote_min_neighbor,
            promote_angle_error_degrees: config.promote_angle_error_degrees,
            promote_translation_error: config.promote_translation_error,
            expand_components: config.expand_components,
            expand_min_support: config.expand_min_support,
            expand_min_inliers: config.expand_min_inliers,
            expand_strong_inliers: config.expand_strong_inliers,
            expand_min_strong_support: config.expand_min_strong_support,
            expand_min_spread: config.expand_min_spread,
            expand_max_hamming: config.expand_max_hamming,
            expand_max_spectral: config.expand_max_spectral,
            expand_min_geometry: config.expand_min_geometry,
            expand_min_neighbor: config.expand_min_neighbor,
            expand_min_correlation: config.expand_min_correlation,
            expand_max_residual: config.expand_max_residual,
            expand_angle_error_degrees: config.expand_angle_error_degrees,
            expand_translation_error: config.expand_translation_error,
            expand_spectral_weight: config.expand_spectral_weight,
            ncc_min_pixels: config.ncc_min_pixels,
            expand_relaxed_min_support: config.expand_relaxed_min_support,
            expand_relaxed_max_hamming: config.expand_relaxed_max_hamming,
            expand_relaxed_min_overlap_ratio: config.expand_relaxed_min_overlap_ratio,
            expand_relaxed_min_geometry: config.expand_relaxed_min_geometry,
            expand_relaxed_min_neighbor: config.expand_relaxed_min_neighbor,
            expand_cluster_max_residual: config.expand_cluster_max_residual,
        }
    }
}

impl Default for StitchParams {
    fn default() -> Self {
        Self {
            measurement: MeasurementParams::default(),
            acceptance: AcceptanceParams::default(),
        }
    }
}

impl StitchParams {
    /// Load parameters from a TOML file, using defaults for missing fields.
    pub fn from_file(path: &Path) -> AppResult<Self> {
        let content = fs::read_to_string(path)?;
        let params = toml::from_str(&content)?;
        Ok(params)
    }

    /// Convert to EdgeMeasurementConfig for use in core library.
    pub fn to_measurement_config(&self) -> EdgeMeasurementConfig {
        EdgeMeasurementConfig {
            matching: MatchConfig {
                spectral_weight: self.measurement.spectral_weight,
                spectral_max_distance: self.measurement.spectral_max_distance,
                ..MatchConfig::default()
            },
            ransac_error: self.measurement.ransac_error,
            min_inliers: self.measurement.min_inliers,
            max_hamming: self.measurement.max_hamming,
            max_residual: self.measurement.max_residual,
            min_spread: self.measurement.min_spread,
            min_geometry: self.measurement.min_geometry,
            min_neighbor: self.measurement.min_neighbor,
            min_correlation: self.measurement.min_correlation,
            expansion_min_inliers: self.measurement.expansion_min_inliers,
            expansion_max_hamming: self.measurement.expansion_max_hamming,
            expansion_max_spectral: self.measurement.expansion_max_spectral,
            expansion_max_residual: self.measurement.expansion_max_residual,
            expansion_min_spread: self.measurement.expansion_min_spread,
            expansion_min_geometry: self.measurement.expansion_min_geometry,
            expansion_min_neighbor: self.measurement.expansion_min_neighbor,
            relaxed_min_inliers: self.measurement.relaxed_min_inliers,
            relaxed_max_hamming: self.measurement.relaxed_max_hamming,
            relaxed_max_residual: self.measurement.relaxed_max_residual,
            relaxed_min_overlap_ratio: self.measurement.relaxed_min_overlap_ratio,
            relaxed_min_correlation: self.measurement.relaxed_min_correlation,
            relaxed_min_geometry: self.measurement.relaxed_min_geometry,
            relaxed_min_neighbor: self.measurement.relaxed_min_neighbor,
            relaxed_min_pixels: self.measurement.relaxed_min_pixels,
            ncc_step: self.measurement.ncc_step,
            ncc_min_pixels: self.measurement.ncc_min_pixels,
            ncc_weight: self.measurement.ncc_weight,
            max_orientation_rms_degrees: self.measurement.max_orientation_rms_degrees,
            max_pair_distance_rms: self.measurement.max_pair_distance_rms,
            corroboration_max_orientation_rms_degrees: self
                .measurement
                .corroboration_max_orientation_rms_degrees,
            corroboration_max_pair_distance_rms: self
                .measurement
                .corroboration_max_pair_distance_rms,
        }
    }

    /// Convert to EdgeAcceptanceConfig for use in core library.
    pub fn to_acceptance_config(&self) -> EdgeAcceptanceConfig {
        EdgeAcceptanceConfig {
            base_min_inliers: self.acceptance.base_min_inliers,
            base_min_correlation: self.acceptance.base_min_correlation,
            min_geometry: self.acceptance.min_geometry,
            min_neighbor: self.acceptance.min_neighbor,
            cycle_confirm: self.acceptance.cycle_confirm,
            cycle_min_inliers: self.acceptance.cycle_min_inliers,
            cycle_min_geometry: self.acceptance.cycle_min_geometry,
            cycle_min_neighbor: self.acceptance.cycle_min_neighbor,
            cycle_angle_error_degrees: self.acceptance.cycle_angle_error_degrees,
            cycle_translation_error: self.acceptance.cycle_translation_error,
            promote_provisional: self.acceptance.promote_provisional,
            promote_min_inliers: self.acceptance.promote_min_inliers,
            promote_min_correlation: self.acceptance.promote_min_correlation,
            promote_min_spread: self.acceptance.promote_min_spread,
            promote_min_geometry: self.acceptance.promote_min_geometry,
            promote_min_neighbor: self.acceptance.promote_min_neighbor,
            promote_angle_error_degrees: self.acceptance.promote_angle_error_degrees,
            promote_translation_error: self.acceptance.promote_translation_error,
            expand_components: self.acceptance.expand_components,
            expand_min_support: self.acceptance.expand_min_support,
            expand_min_inliers: self.acceptance.expand_min_inliers,
            expand_strong_inliers: self.acceptance.expand_strong_inliers,
            expand_min_strong_support: self.acceptance.expand_min_strong_support,
            expand_min_spread: self.acceptance.expand_min_spread,
            expand_max_hamming: self.acceptance.expand_max_hamming,
            expand_max_spectral: self.acceptance.expand_max_spectral,
            expand_min_geometry: self.acceptance.expand_min_geometry,
            expand_min_neighbor: self.acceptance.expand_min_neighbor,
            expand_min_correlation: self.acceptance.expand_min_correlation,
            expand_max_residual: self.acceptance.expand_max_residual,
            expand_angle_error_degrees: self.acceptance.expand_angle_error_degrees,
            expand_translation_error: self.acceptance.expand_translation_error,
            expand_spectral_weight: self.acceptance.expand_spectral_weight,
            ncc_min_pixels: self.acceptance.ncc_min_pixels,
            expand_relaxed_min_support: self.acceptance.expand_relaxed_min_support,
            expand_relaxed_max_hamming: self.acceptance.expand_relaxed_max_hamming,
            expand_relaxed_min_overlap_ratio: self.acceptance.expand_relaxed_min_overlap_ratio,
            expand_relaxed_min_geometry: self.acceptance.expand_relaxed_min_geometry,
            expand_relaxed_min_neighbor: self.acceptance.expand_relaxed_min_neighbor,
            expand_cluster_max_residual: self.acceptance.expand_cluster_max_residual,
        }
    }
}

/// Generate a default TOML configuration file as a string.
pub fn default_config_toml() -> &'static str {
    r#"[measurement]
min_inliers = 2
min_correlation = 0.60
min_geometry = 40.0
min_neighbor = 0.25
min_spread = 8.0
ransac_error = 8.0
max_hamming = 40.0
max_residual = 4.5
expansion_min_inliers = 2
expansion_max_hamming = 64.0
expansion_max_spectral = 9999.0
expansion_max_residual = 4.5
expansion_min_spread = 8.0
expansion_min_geometry = 40.0
expansion_min_neighbor = 0.25
relaxed_min_inliers = 2
relaxed_max_hamming = 12.0
relaxed_max_residual = 5.0
relaxed_min_overlap_ratio = 0.55
relaxed_min_correlation = 0.50
relaxed_min_geometry = 55.0
relaxed_min_neighbor = 0.50
relaxed_min_pixels = 200
spectral_weight = 20.0
spectral_max_distance = 0.8
ncc_step = 2
ncc_min_pixels = 20
ncc_weight = 50.0
max_orientation_rms_degrees = 3.0
max_pair_distance_rms = 1.25
corroboration_max_orientation_rms_degrees = 4.0
corroboration_max_pair_distance_rms = 1.4

[acceptance]
base_min_inliers = 3
base_min_correlation = 0.75
min_geometry = 40.0
min_neighbor = 0.25
cycle_confirm = true
cycle_min_inliers = 2
cycle_min_geometry = 0.0
cycle_min_neighbor = 0.0
cycle_angle_error_degrees = 8.0
cycle_translation_error = 12.0
promote_provisional = true
promote_min_inliers = 2
promote_min_correlation = 0.60
promote_min_spread = 8.0
promote_min_geometry = 40.0
promote_min_neighbor = 0.25
promote_angle_error_degrees = 6.0
promote_translation_error = 8.0
expand_components = true
expand_min_support = 2
expand_min_inliers = 2
expand_strong_inliers = 3
expand_min_strong_support = 1
expand_min_spread = 8.0
expand_max_hamming = 64.0
expand_max_spectral = 9999.0
expand_min_geometry = 40.0
expand_min_neighbor = 0.25
expand_min_correlation = 0.60
expand_max_residual = 4.5
expand_angle_error_degrees = 8.0
expand_translation_error = 12.0
expand_spectral_weight = 20.0
ncc_min_pixels = 20
expand_relaxed_min_support = 2
expand_relaxed_max_hamming = 14.0
expand_relaxed_min_overlap_ratio = 0.65
expand_relaxed_min_geometry = 55.0
expand_relaxed_min_neighbor = 0.50
expand_cluster_max_residual = 6.0
"#
}
