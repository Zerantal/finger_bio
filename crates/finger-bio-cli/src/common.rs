use std::error::Error;

use clap::ValueEnum;
use finger_bio_core::{
    DescriptorMode, FeatureConfig, ForegroundConfig, TopologyPolarity, TopologyThinningAlgorithm,
};

pub(crate) type AppError = Box<dyn Error + Send + Sync>;
pub(crate) type AppResult<T> = Result<T, AppError>;

pub(crate) const CONTACT_BLOB_MIN_AREA: usize = 4;
pub(crate) const CONTACT_BLOB_MAX_PER_MASK: usize = 4;
/// Native upscale factor used before topology thinning.
pub(crate) use finger_bio_core::DEFAULT_TOPOLOGY_THINNING_SCALE;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(crate) enum DescriptorChoice {
    Random,
    Context,
    #[default]
    Hybrid,
    Profile,
    Structural,
}

pub(crate) fn descriptor_choice_name(value: DescriptorChoice) -> &'static str {
    match value {
        DescriptorChoice::Random => "random",
        DescriptorChoice::Context => "context",
        DescriptorChoice::Hybrid => "hybrid",
        DescriptorChoice::Profile => "profile",
        DescriptorChoice::Structural => "structural",
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(crate) enum TopologyThinningChoice {
    #[default]
    ZhangSuen,
    GuoHall,
}

pub(crate) fn topology_thinning_choice_name(value: TopologyThinningChoice) -> &'static str {
    match value {
        TopologyThinningChoice::ZhangSuen => "zhang-suen",
        TopologyThinningChoice::GuoHall => "guo-hall",
    }
}

impl From<TopologyThinningChoice> for TopologyThinningAlgorithm {
    fn from(value: TopologyThinningChoice) -> Self {
        match value {
            TopologyThinningChoice::ZhangSuen => Self::ZhangSuen,
            TopologyThinningChoice::GuoHall => Self::GuoHall,
        }
    }
}

impl From<DescriptorChoice> for DescriptorMode {
    fn from(value: DescriptorChoice) -> Self {
        match value {
            DescriptorChoice::Random => Self::Random,
            DescriptorChoice::Context => Self::Context,
            DescriptorChoice::Hybrid => Self::Hybrid,
            DescriptorChoice::Profile => Self::Profile,
            DescriptorChoice::Structural => Self::Structural,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FrameFeatureOptions {
    pub(crate) max_features: usize,
    pub(crate) min_response_percentile: f64,
    pub(crate) min_coherence: f64,
    pub(crate) nonmax_radius: usize,
    pub(crate) ridge_foreground: bool,
    pub(crate) topology_polarity: TopologyPolarity,
    pub(crate) topology_thinning: TopologyThinningChoice,
}

pub(crate) fn feature_config_for_descriptor(descriptor_mode: DescriptorChoice) -> FeatureConfig {
    FeatureConfig {
        descriptor_mode: descriptor_mode.into(),
        ..FeatureConfig::default()
    }
}

pub(crate) fn frame_feature_config(
    descriptor_mode: DescriptorChoice,
    options: FrameFeatureOptions,
) -> FeatureConfig {
    FeatureConfig {
        max_features: options.max_features,
        min_response_percentile: options.min_response_percentile,
        min_coherence: options.min_coherence,
        nonmax_radius: options.nonmax_radius,
        descriptor_mode: descriptor_mode.into(),
        topology_polarity: options.topology_polarity,
        topology_thinning: options.topology_thinning.into(),
        topology_thinning_scale: DEFAULT_TOPOLOGY_THINNING_SCALE,
        foreground: ForegroundConfig {
            ridge_filter: options.ridge_foreground,
            ..ForegroundConfig::default()
        },
        ..FeatureConfig::default()
    }
}

pub(crate) fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

pub(crate) fn parse_seeds(value: &str) -> AppResult<Vec<u64>> {
    value
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| Ok(part.trim().parse()?))
        .collect()
}

pub(crate) fn safe_name(value: &str) -> String {
    let value: String = value
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    value.trim_matches('_').to_owned()
}

pub(crate) fn program_arguments_report() -> String {
    let arguments: Vec<_> = std::env::args_os()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect();
    let command = arguments
        .iter()
        .map(|argument| shell_quote(argument))
        .collect::<Vec<_>>()
        .join(" ");
    let mut report = format!("\ncommand: {command}\nprogram_arguments:\n");
    for argument in arguments.iter().skip(1) {
        report.push_str(&format!("- {}\n", shell_quote(argument)));
    }
    report
}

pub(crate) fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "_@%+=:,./-".contains(character))
    {
        value.to_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\"'\"'"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_seed_lists_and_safe_names() {
        assert_eq!(parse_seeds("1, 2,3").unwrap(), [1, 2, 3]);
        assert_eq!(safe_name("FVC2002_DB3_B:101"), "FVC2002_DB3_B_101");
    }

    #[test]
    fn shell_quotes_arguments_for_reproducible_reports() {
        assert_eq!(shell_quote("--jobs"), "--jobs");
        assert_eq!(shell_quote("two words"), "'two words'");
        assert_eq!(shell_quote("it's"), "'it'\"'\"'s'");
        assert_eq!(shell_quote(""), "''");
    }
}
