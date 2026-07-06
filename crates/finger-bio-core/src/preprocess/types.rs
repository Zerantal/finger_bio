use std::error::Error;
use std::fmt;

/// Invalid preprocessing configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PreprocessError {
    InvalidPercentiles,
    InvalidGaborConfig,
}

impl fmt::Display for PreprocessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPercentiles => {
                formatter.write_str("percentiles must be finite and satisfy 0 <= low <= high <= 100")
            }
            Self::InvalidGaborConfig => formatter.write_str(
                "Gabor configuration requires orientations > 0 and finite positive wavelength, sigma, gamma, and response scale",
            ),
        }
    }
}

impl Error for PreprocessError {}
