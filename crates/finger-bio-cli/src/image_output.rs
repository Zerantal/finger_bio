use std::path::Path;

use crate::common::AppResult;

pub(crate) fn save_rgb_png(
    path: &Path,
    width: usize,
    height: usize,
    pixels: &[u8],
) -> AppResult<()> {
    image::save_buffer(
        path,
        pixels,
        width as u32,
        height as u32,
        image::ColorType::Rgb8,
    )?;
    Ok(())
}

pub(crate) fn save_rgba_png(
    path: &Path,
    width: usize,
    height: usize,
    pixels: &[u8],
) -> AppResult<()> {
    image::save_buffer(
        path,
        pixels,
        width as u32,
        height as u32,
        image::ColorType::Rgba8,
    )?;
    Ok(())
}

pub(crate) fn gray_to_rgb(pixels: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(pixels.len() * 3);
    for value in pixels {
        rgb.extend([*value, *value, *value]);
    }
    rgb
}
