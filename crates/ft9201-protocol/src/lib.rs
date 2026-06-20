//! FT9201 USB protocol constants and frame-level types.
//!
//! USB transport will be migrated from the C libusb probe in a later step.

pub const USB_VENDOR_ID: u16 = 0x2808;
pub const USB_PRODUCT_ID: u16 = 0x93a9;
pub const USB_INTERFACE: u8 = 0;
pub const BULK_OUT_ENDPOINT: u8 = 0x02;
pub const BULK_IN_ENDPOINT: u8 = 0x83;

pub const IMAGE_WIDTH: usize = 64;
pub const IMAGE_HEIGHT: usize = 80;
pub const IMAGE_BYTES: usize = IMAGE_WIDTH * IMAGE_HEIGHT;
pub const FRAME_HEADER: [u8; 2] = [0xc5, 0xc5];
pub const FRAME_BYTES: usize = IMAGE_BYTES + FRAME_HEADER.len();

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FrameError {
    InvalidLength { expected: usize, actual: usize },
    InvalidHeader([u8; 2]),
}

/// Strip and validate the two-byte FT9201 bulk-frame header.
///
/// # Errors
///
/// Returns [`FrameError::InvalidLength`] for a short or oversized frame and
/// [`FrameError::InvalidHeader`] when the frame does not begin with `c5 c5`.
pub fn image_from_frame(frame: &[u8]) -> Result<&[u8], FrameError> {
    if frame.len() != FRAME_BYTES {
        return Err(FrameError::InvalidLength {
            expected: FRAME_BYTES,
            actual: frame.len(),
        });
    }
    let header = [frame[0], frame[1]];
    if header != FRAME_HEADER {
        return Err(FrameError::InvalidHeader(header));
    }
    Ok(&frame[FRAME_HEADER.len()..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_valid_frame_header() {
        let mut frame = vec![0_u8; FRAME_BYTES];
        frame[..2].copy_from_slice(&FRAME_HEADER);
        assert_eq!(image_from_frame(&frame).unwrap().len(), IMAGE_BYTES);
    }

    #[test]
    fn rejects_invalid_frame_header() {
        let frame = vec![0_u8; FRAME_BYTES];
        assert_eq!(
            image_from_frame(&frame),
            Err(FrameError::InvalidHeader([0, 0]))
        );
    }
}
