//! Validated 8-bit grayscale image storage and RAW/PGM codecs.

use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use crate::ImageDimensions;

/// An owned, row-major, 8-bit grayscale image.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrayImage {
    dimensions: ImageDimensions,
    pixels: Vec<u8>,
}

impl GrayImage {
    /// Construct an image from validated dimensions and row-major pixels.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidDimensions`] for zero or overflowing
    /// dimensions and [`ImageError::PixelCountMismatch`] when the pixel buffer
    /// does not contain exactly `width * height` bytes.
    pub fn new(dimensions: ImageDimensions, pixels: Vec<u8>) -> Result<Self, ImageError> {
        let expected = validate_dimensions(dimensions)?;
        if pixels.len() != expected {
            return Err(ImageError::PixelCountMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self { dimensions, pixels })
    }

    /// Decode headerless row-major 8-bit grayscale bytes.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::new`].
    pub fn from_raw(bytes: &[u8], dimensions: ImageDimensions) -> Result<Self, ImageError> {
        Self::new(dimensions, bytes.to_vec())
    }

    /// Decode either a P2/P5 PGM image or headerless raw grayscale bytes.
    ///
    /// PGM dimensions come from the PGM header. `raw_dimensions` are used only
    /// when the input does not begin with `P2` or `P5`.
    ///
    /// # Errors
    ///
    /// Returns an image validation or PGM parse error when the input is invalid.
    pub fn decode(bytes: &[u8], raw_dimensions: ImageDimensions) -> Result<Self, ImageError> {
        if bytes.starts_with(b"P2") || bytes.starts_with(b"P5") {
            Self::from_pgm(bytes)
        } else {
            Self::from_raw(bytes, raw_dimensions)
        }
    }

    /// Parse an ASCII P2 or binary P5 portable graymap.
    ///
    /// Samples with a maximum value below 255 are scaled to the full 8-bit
    /// range using round-to-nearest integer arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidPgm`] for malformed headers, unsupported
    /// maximum values, truncated rasters, or out-of-range samples.
    pub fn from_pgm(bytes: &[u8]) -> Result<Self, ImageError> {
        let mut tokens = PgmTokens::new(bytes);
        let magic = tokens.next_required("magic")?;
        let width = parse_usize(tokens.next_required("width")?, "width")?;
        let height = parse_usize(tokens.next_required("height")?, "height")?;
        let max_value = parse_u16(tokens.next_required("maximum value")?, "maximum value")?;
        if max_value == 0 || max_value > 255 {
            return Err(ImageError::InvalidPgm(format!(
                "unsupported maximum value {max_value}"
            )));
        }

        let dimensions = ImageDimensions { width, height };
        let expected = validate_dimensions(dimensions)?;
        let pixels = match magic {
            b"P2" => decode_p2(&mut tokens, expected, max_value)?,
            b"P5" => decode_p5(bytes, tokens.position(), expected, max_value)?,
            _ => {
                return Err(ImageError::InvalidPgm(format!(
                    "unsupported magic {}",
                    String::from_utf8_lossy(magic)
                )));
            }
        };
        Self::new(dimensions, pixels)
    }

    /// Read and decode a PGM or headerless raw image from disk.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Io`] if the file cannot be read, or a decode error
    /// if its contents are invalid.
    pub fn load(
        path: impl AsRef<Path>,
        raw_dimensions: ImageDimensions,
    ) -> Result<Self, ImageError> {
        let bytes = fs::read(path).map_err(ImageError::Io)?;
        Self::decode(&bytes, raw_dimensions)
    }

    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions {
        self.dimensions
    }

    #[must_use]
    pub const fn width(&self) -> usize {
        self.dimensions.width
    }

    #[must_use]
    pub const fn height(&self) -> usize {
        self.dimensions.height
    }

    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    #[must_use]
    pub fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }

    pub(crate) fn from_validated_pixels(dimensions: ImageDimensions, pixels: Vec<u8>) -> Self {
        debug_assert_eq!(dimensions.checked_pixel_count(), Some(pixels.len()));
        Self { dimensions, pixels }
    }

    #[must_use]
    pub fn to_pgm_bytes(&self) -> Vec<u8> {
        let header = format!("P5\n{} {}\n255\n", self.width(), self.height());
        let mut output = Vec::with_capacity(header.len() + self.pixels.len());
        output.extend_from_slice(header.as_bytes());
        output.extend_from_slice(&self.pixels);
        output
    }

    /// Write a binary P5 PGM, creating parent directories when needed.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Io`] if a directory cannot be created or the file
    /// cannot be written.
    pub fn save_pgm(&self, path: impl AsRef<Path>) -> Result<(), ImageError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(ImageError::Io)?;
        }
        fs::write(path, self.to_pgm_bytes()).map_err(ImageError::Io)
    }
}

/// Errors returned by grayscale image validation and decoding.
#[derive(Debug)]
pub enum ImageError {
    InvalidDimensions(ImageDimensions),
    PixelCountMismatch { expected: usize, actual: usize },
    InvalidPgm(String),
    Io(io::Error),
}

impl fmt::Display for ImageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions(dimensions) => write!(
                formatter,
                "invalid image dimensions {}x{}",
                dimensions.width, dimensions.height
            ),
            Self::PixelCountMismatch { expected, actual } => {
                write!(
                    formatter,
                    "pixel count {actual} does not match expected {expected}"
                )
            }
            Self::InvalidPgm(message) => write!(formatter, "invalid PGM: {message}"),
            Self::Io(error) => write!(formatter, "image I/O error: {error}"),
        }
    }
}

impl Error for ImageError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidDimensions(_) | Self::PixelCountMismatch { .. } | Self::InvalidPgm(_) => {
                None
            }
        }
    }
}

fn validate_dimensions(dimensions: ImageDimensions) -> Result<usize, ImageError> {
    if dimensions.width == 0 || dimensions.height == 0 {
        return Err(ImageError::InvalidDimensions(dimensions));
    }
    dimensions
        .width
        .checked_mul(dimensions.height)
        .ok_or(ImageError::InvalidDimensions(dimensions))
}

fn decode_p2(
    tokens: &mut PgmTokens<'_>,
    expected: usize,
    max_value: u16,
) -> Result<Vec<u8>, ImageError> {
    let mut pixels = Vec::with_capacity(expected);
    for index in 0..expected {
        let token = tokens
            .next()
            .ok_or_else(|| ImageError::InvalidPgm(format!("missing P2 sample {index}")))?;
        let sample = parse_u16(token, "P2 sample")?;
        pixels.push(scale_sample(sample, max_value)?);
    }
    Ok(pixels)
}

fn decode_p5(
    bytes: &[u8],
    header_end: usize,
    expected: usize,
    max_value: u16,
) -> Result<Vec<u8>, ImageError> {
    let raster_start = consume_raster_separator(bytes, header_end)?;
    let available = bytes.len().saturating_sub(raster_start);
    if available < expected {
        return Err(ImageError::InvalidPgm(format!(
            "short P5 raster: expected {expected} bytes, found {available}"
        )));
    }
    let raster = &bytes[raster_start..raster_start + expected];
    if max_value == 255 {
        return Ok(raster.to_vec());
    }
    raster
        .iter()
        .map(|sample| scale_sample(u16::from(*sample), max_value))
        .collect()
}

fn consume_raster_separator(bytes: &[u8], position: usize) -> Result<usize, ImageError> {
    let Some(separator) = bytes.get(position) else {
        return Err(ImageError::InvalidPgm(
            "missing whitespace before P5 raster".to_owned(),
        ));
    };
    if !separator.is_ascii_whitespace() {
        return Err(ImageError::InvalidPgm(
            "missing whitespace before P5 raster".to_owned(),
        ));
    }
    if *separator == b'\r' && bytes.get(position + 1) == Some(&b'\n') {
        Ok(position + 2)
    } else {
        Ok(position + 1)
    }
}

fn scale_sample(sample: u16, max_value: u16) -> Result<u8, ImageError> {
    if sample > max_value {
        return Err(ImageError::InvalidPgm(format!(
            "sample {sample} exceeds maximum value {max_value}"
        )));
    }
    let scaled = (u32::from(sample) * 255 + u32::from(max_value) / 2) / u32::from(max_value);
    u8::try_from(scaled).map_err(|_| ImageError::InvalidPgm("scaled sample exceeds 255".to_owned()))
}

fn parse_usize(token: &[u8], name: &str) -> Result<usize, ImageError> {
    parse_ascii(token, name)
}

fn parse_u16(token: &[u8], name: &str) -> Result<u16, ImageError> {
    parse_ascii(token, name)
}

fn parse_ascii<T>(token: &[u8], name: &str) -> Result<T, ImageError>
where
    T: std::str::FromStr,
{
    let text = std::str::from_utf8(token)
        .map_err(|_| ImageError::InvalidPgm(format!("{name} is not ASCII")))?;
    text.parse()
        .map_err(|_| ImageError::InvalidPgm(format!("invalid {name}: {text}")))
}

struct PgmTokens<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> PgmTokens<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    const fn position(&self) -> usize {
        self.position
    }

    fn next_required(&mut self, name: &str) -> Result<&'a [u8], ImageError> {
        self.next()
            .ok_or_else(|| ImageError::InvalidPgm(format!("missing {name}")))
    }

    fn next(&mut self) -> Option<&'a [u8]> {
        self.skip_separators();
        if self.position >= self.bytes.len() {
            return None;
        }
        let start = self.position;
        while self.position < self.bytes.len()
            && !self.bytes[self.position].is_ascii_whitespace()
            && self.bytes[self.position] != b'#'
        {
            self.position += 1;
        }
        Some(&self.bytes[start..self.position])
    }

    fn skip_separators(&mut self) {
        loop {
            while self.position < self.bytes.len()
                && self.bytes[self.position].is_ascii_whitespace()
            {
                self.position += 1;
            }
            if self.bytes.get(self.position) != Some(&b'#') {
                return;
            }
            while self.position < self.bytes.len()
                && !matches!(self.bytes[self.position], b'\n' | b'\r')
            {
                self.position += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_BY_TWO: ImageDimensions = ImageDimensions {
        width: 2,
        height: 2,
    };

    #[test]
    fn validates_pixel_count() {
        let error = GrayImage::new(TWO_BY_TWO, vec![0; 3]).unwrap_err();
        assert!(matches!(
            error,
            ImageError::PixelCountMismatch {
                expected: 4,
                actual: 3
            }
        ));
    }

    #[test]
    fn decodes_raw_image() {
        let image = GrayImage::decode(&[1, 2, 3, 4], TWO_BY_TWO).unwrap();
        assert_eq!(image.dimensions(), TWO_BY_TWO);
        assert_eq!(image.pixels(), &[1, 2, 3, 4]);
    }

    #[test]
    fn decodes_commented_ascii_pgm_and_scales_samples() {
        let pgm = b"P2\n# dimensions\n2 2\n15\n0 5 # middle\n10 15\n";
        let image = GrayImage::from_pgm(pgm).unwrap();
        assert_eq!(image.dimensions(), TWO_BY_TWO);
        assert_eq!(image.pixels(), &[0, 85, 170, 255]);
    }

    #[test]
    fn decodes_binary_pgm_without_eating_whitespace_valued_pixels() {
        let mut pgm = b"P5\n2 2\n255\n".to_vec();
        pgm.extend_from_slice(&[b'\n', b' ', 128, 255]);
        let image = GrayImage::from_pgm(&pgm).unwrap();
        assert_eq!(image.pixels(), &[10, 32, 128, 255]);
    }

    #[test]
    fn decodes_binary_pgm_with_crlf_separator() {
        let mut pgm = b"P5\r\n2 2\r\n255\r\n".to_vec();
        pgm.extend_from_slice(&[0, 64, 128, 255]);
        let image = GrayImage::from_pgm(&pgm).unwrap();
        assert_eq!(image.pixels(), &[0, 64, 128, 255]);
    }

    #[test]
    fn rejects_short_binary_raster() {
        let error = GrayImage::from_pgm(b"P5\n2 2\n255\n\0\x01").unwrap_err();
        assert!(matches!(error, ImageError::InvalidPgm(_)));
        assert!(error.to_string().contains("short P5 raster"));
    }

    #[test]
    fn rejects_out_of_range_ascii_sample() {
        let error = GrayImage::from_pgm(b"P2\n1 1\n15\n16\n").unwrap_err();
        assert!(error.to_string().contains("exceeds maximum"));
    }

    #[test]
    fn writes_binary_pgm_round_trip() {
        let source = GrayImage::new(TWO_BY_TWO, vec![10, 32, 128, 255]).unwrap();
        let encoded = source.to_pgm_bytes();
        let decoded = GrayImage::from_pgm(&encoded).unwrap();
        assert_eq!(decoded, source);
    }

    #[test]
    fn saves_and_loads_binary_pgm_file() {
        let source = GrayImage::new(TWO_BY_TWO, vec![0, 64, 128, 255]).unwrap();
        let path = std::env::temp_dir().join(format!(
            "finger-bio-image-test-{}-{:?}.pgm",
            std::process::id(),
            std::thread::current().id()
        ));

        source.save_pgm(&path).unwrap();
        let decoded = GrayImage::load(&path, TWO_BY_TWO).unwrap();
        fs::remove_file(path).unwrap();

        assert_eq!(decoded, source);
    }
}
