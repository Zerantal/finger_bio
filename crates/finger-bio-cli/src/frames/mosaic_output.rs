use std::collections::HashSet;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use finger_bio_core::GrayImage;

use super::coverage::Placement;
use super::*;

pub(super) fn rotate(image: &GrayImage, angle_degrees: f64) -> Vec<Option<u8>> {
    rotate_scaled_nearest(image, angle_degrees, 1)
}

fn rotate_scaled_nearest(image: &GrayImage, angle_degrees: f64, scale: usize) -> Vec<Option<u8>> {
    let scale = scale.max(1);
    if angle_degrees == 0.0 {
        return scale_image_nearest(image, scale);
    }
    let angle = angle_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let cx = (image.width() - 1) as f64 / 2.0;
    let cy = (image.height() - 1) as f64 / 2.0;
    let out_width = image.width() * scale;
    let out_height = image.height() * scale;
    let mut output = vec![None; out_width * out_height];
    for y in 0..out_height {
        let yy = scaled_output_coordinate(y, scale) - cy;
        for x in 0..out_width {
            let xx = scaled_output_coordinate(x, scale) - cx;
            let sx = cosine * xx + sine * yy + cx;
            let sy = -sine * xx + cosine * yy + cy;
            let ix = sx.round_ties_even() as isize;
            let iy = sy.round_ties_even() as isize;
            if ix >= 0 && iy >= 0 && ix < image.width() as isize && iy < image.height() as isize {
                output[y * out_width + x] =
                    Some(image.pixels()[iy as usize * image.width() + ix as usize]);
            }
        }
    }
    output
}

fn rotate_scaled_bilinear(image: &GrayImage, angle_degrees: f64, scale: usize) -> Vec<Option<u8>> {
    let scale = scale.max(1);
    if angle_degrees == 0.0 && scale == 1 {
        return image.pixels().iter().copied().map(Some).collect();
    }
    let angle = angle_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let cx = (image.width() - 1) as f64 / 2.0;
    let cy = (image.height() - 1) as f64 / 2.0;
    let out_width = image.width() * scale;
    let out_height = image.height() * scale;
    let mut output = vec![None; out_width * out_height];
    for y in 0..out_height {
        let yy = scaled_output_coordinate(y, scale) - cy;
        for x in 0..out_width {
            let xx = scaled_output_coordinate(x, scale) - cx;
            let sx = cosine * xx + sine * yy + cx;
            let sy = -sine * xx + cosine * yy + cy;
            output[y * out_width + x] = bilinear_sample(image, sx, sy);
        }
    }
    output
}

fn scale_image_nearest(image: &GrayImage, scale: usize) -> Vec<Option<u8>> {
    let out_width = image.width() * scale;
    let out_height = image.height() * scale;
    let mut output = vec![None; out_width * out_height];
    for y in 0..out_height {
        let source_y = y / scale;
        for x in 0..out_width {
            let source_x = x / scale;
            output[y * out_width + x] = Some(image.pixels()[source_y * image.width() + source_x]);
        }
    }
    output
}

fn scaled_output_coordinate(value: usize, scale: usize) -> f64 {
    (value as f64 + 0.5) / scale as f64 - 0.5
}

fn bilinear_sample(image: &GrayImage, x: f64, y: f64) -> Option<u8> {
    if !(0.0..=(image.width() - 1) as f64).contains(&x)
        || !(0.0..=(image.height() - 1) as f64).contains(&y)
    {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let wx = x - x0 as f64;
    let wy = y - y0 as f64;
    let top_left = f64::from(image.pixels()[y0 * image.width() + x0]);
    let top_right = f64::from(image.pixels()[y0 * image.width() + x1]);
    let bottom_left = f64::from(image.pixels()[y1 * image.width() + x0]);
    let bottom_right = f64::from(image.pixels()[y1 * image.width() + x1]);
    let top = top_left.mul_add(1.0 - wx, top_right * wx);
    let bottom = bottom_left.mul_add(1.0 - wx, bottom_right * wx);
    Some(top.mul_add(1.0 - wy, bottom * wy).round().clamp(0.0, 255.0) as u8)
}

pub(super) fn contact_sheet(
    frames: &[GrayImage],
    columns: usize,
) -> AppResult<(GrayImage, usize, usize)> {
    let padding = 4;
    let rows = frames.len().div_ceil(columns);
    let out_width = columns * WIDTH + (columns + 1) * padding;
    let out_height = rows * HEIGHT + (rows + 1) * padding;
    let mut output = vec![255_u8; out_width * out_height];
    for (index, frame) in frames.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        let x0 = padding + column * (WIDTH + padding);
        let y0 = padding + row * (HEIGHT + padding);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                output[(y0 + y) * out_width + x0 + x] = frame.pixels()[y * WIDTH + x];
            }
        }
    }
    Ok((
        GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: out_width,
                height: out_height,
            },
            output,
        )?,
        out_width,
        out_height,
    ))
}

pub(super) fn compose_mosaic(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    placements: &[Option<(isize, isize, f64)>],
) -> AppResult<(GrayImage, usize, usize)> {
    let mut used = Vec::new();
    for (index, placement) in placements.iter().enumerate() {
        if let Some((x, y, angle)) = placement {
            used.push((index, *x, *y, *angle));
        }
    }
    let (mosaic, width, height, _) = compose_used_mosaic(
        frames,
        foregrounds,
        &used,
        MosaicRenderOptions {
            scale: FRAME_STITCH_MOSAIC_RENDER_SCALE,
            smooth_pixels: true,
        },
    )?;
    Ok((mosaic, width, height))
}

pub(super) fn compose_mosaic_with_occupied(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    placements: &[Placement],
) -> AppResult<(GrayImage, usize, usize, usize)> {
    let used: Vec<_> = placements
        .iter()
        .map(|placement| {
            (
                placement.frame - 1,
                placement.x,
                placement.y,
                placement.rotation_degrees,
            )
        })
        .collect();
    compose_used_mosaic(
        frames,
        foregrounds,
        &used,
        MosaicRenderOptions {
            scale: 1,
            smooth_pixels: false,
        },
    )
}

pub(super) fn write_layered_mosaic_tiff(
    path: &Path,
    frames: &[GrayImage],
    placements: &[Option<(isize, isize, f64)>],
) -> AppResult<()> {
    let used: Vec<_> = placements
        .iter()
        .enumerate()
        .filter_map(|(index, placement)| placement.map(|(x, y, angle)| (index, x, y, angle)))
        .collect();
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut tiff = tiff::encoder::TiffEncoder::new(writer)?;
    if used.is_empty() {
        tiff.write_image::<tiff::encoder::colortype::RGBA8>(1, 1, &[255, 255, 255, 0])?;
        return Ok(());
    }
    let scale = FRAME_STITCH_MOSAIC_RENDER_SCALE;
    let canvas = mosaic_render_canvas(frames, &used, scale);
    for (frame_index, x0, y0, angle) in used {
        let frame = &frames[frame_index];
        let frame_width = frame.width() * scale;
        let frame_height = frame.height() * scale;
        let rotated = rotate_scaled_bilinear(frame, angle, scale);
        let mut layer = vec![0_u8; canvas.width * canvas.height * 4];
        for pixel in layer.chunks_exact_mut(4) {
            pixel[0] = 255;
            pixel[1] = 255;
            pixel[2] = 255;
            pixel[3] = 0;
        }
        let scaled_x0 = x0 * scale as isize;
        let scaled_y0 = y0 * scale as isize;
        for y in 0..frame_height {
            for x in 0..frame_width {
                let Some(value) = rotated[y * frame_width + x] else {
                    continue;
                };
                let output_x = (scaled_x0 - canvas.min_x) as usize + x;
                let output_y = (scaled_y0 - canvas.min_y) as usize + y;
                let output = (output_y * canvas.width + output_x) * 4;
                layer[output] = value;
                layer[output + 1] = value;
                layer[output + 2] = value;
                layer[output + 3] = 255;
            }
        }
        let label = layered_mosaic_label(frame_index, x0, y0, angle);
        let mut image = tiff.new_image::<tiff::encoder::colortype::RGBA8>(
            canvas.width as u32,
            canvas.height as u32,
        )?;
        image
            .encoder()
            .write_tag(tiff::tags::Tag::ImageDescription, label.as_str())?;
        image
            .encoder()
            .write_tag(tiff::tags::Tag::Unknown(285), label.as_str())?;
        image.write_data(&layer)?;
    }
    Ok(())
}

fn layered_mosaic_label(frame_index: usize, x: isize, y: isize, angle_degrees: f64) -> String {
    format!(
        "{} x={:+} y={:+} angle={:+.2}",
        frame_name(frame_index),
        x,
        y,
        angle_degrees
    )
}

#[derive(Clone, Copy)]
struct MosaicRenderOptions {
    scale: usize,
    smooth_pixels: bool,
}

#[derive(Clone, Copy)]
struct MosaicRenderCanvas {
    min_x: isize,
    min_y: isize,
    width: usize,
    height: usize,
}

fn mosaic_render_canvas(
    frames: &[GrayImage],
    used: &[(usize, isize, isize, f64)],
    scale: usize,
) -> MosaicRenderCanvas {
    let mut corners = Vec::new();
    for (index, x0, y0, _) in used {
        let frame = &frames[*index];
        let frame_width = frame.width() * scale;
        let frame_height = frame.height() * scale;
        let scaled_x = *x0 * scale as isize;
        let scaled_y = *y0 * scale as isize;
        corners.push((scaled_x, scaled_y));
        corners.push((
            scaled_x + frame_width as isize,
            scaled_y + frame_height as isize,
        ));
    }
    let min_x = corners.iter().map(|(x, _)| *x).min().unwrap_or(0);
    let min_y = corners.iter().map(|(_, y)| *y).min().unwrap_or(0);
    let max_x = corners.iter().map(|(x, _)| *x).max().unwrap_or(1);
    let max_y = corners.iter().map(|(_, y)| *y).max().unwrap_or(1);
    MosaicRenderCanvas {
        min_x,
        min_y,
        width: (max_x - min_x).max(1) as usize,
        height: (max_y - min_y).max(1) as usize,
    }
}

fn compose_used_mosaic(
    frames: &[GrayImage],
    foregrounds: Option<&[GrayImage]>,
    used: &[(usize, isize, isize, f64)],
    options: MosaicRenderOptions,
) -> AppResult<(GrayImage, usize, usize, usize)> {
    let scale = options.scale.max(1);
    let mut rotated = Vec::new();
    for (index, _, _, angle) in used {
        let frame = &frames[*index];
        let frame_width = frame.width() * scale;
        let frame_height = frame.height() * scale;
        let image = if options.smooth_pixels {
            rotate_scaled_bilinear(frame, *angle, scale)
        } else {
            rotate_scaled_nearest(frame, *angle, scale)
        };
        let foreground = foregrounds
            .map(|foregrounds| rotate_scaled_nearest(&foregrounds[*index], *angle, scale));
        rotated.push((*index, image, foreground, frame_width, frame_height));
    }
    if used.is_empty() {
        let image = GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: 1,
                height: 1,
            },
            vec![255],
        )?;
        return Ok((image, 1, 1, 0));
    }
    let canvas = mosaic_render_canvas(frames, used, scale);
    let out_width = canvas.width;
    let out_height = canvas.height;
    let mut pixels = vec![255_u8; out_width * out_height];
    let mut support = vec![-1_i16; out_width * out_height];
    for ((_, x0, y0, _), (_, image, foreground, frame_width, frame_height)) in
        used.iter().zip(rotated.iter())
    {
        let scaled_x0 = *x0 * scale as isize;
        let scaled_y0 = *y0 * scale as isize;
        for y in 0..*frame_height {
            for x in 0..*frame_width {
                let Some(value) = image[y * frame_width + x] else {
                    continue;
                };
                let ox = (scaled_x0 - canvas.min_x) as usize + x;
                let oy = (scaled_y0 - canvas.min_y) as usize + y;
                let index = oy * out_width + ox;
                let candidate_support = foreground
                    .as_ref()
                    .and_then(|mask| mask[y * frame_width + x])
                    .map(i16::from)
                    .unwrap_or(1);
                if candidate_support > support[index] {
                    support[index] = candidate_support;
                    pixels[index] = value;
                }
            }
        }
    }
    let occupied = support.iter().filter(|value| **value >= 0).count();
    Ok((
        GrayImage::new(
            finger_bio_core::ImageDimensions {
                width: out_width,
                height: out_height,
            },
            pixels,
        )?,
        out_width,
        out_height,
        occupied,
    ))
}

pub(super) fn unique_area(
    placements: &[Placement],
    candidate: Option<(isize, isize, f64, usize)>,
    frames: &[GrayImage],
) -> usize {
    let mut occupied = HashSet::new();
    for placement in placements {
        let mask = rotate(&frames[placement.frame - 1], placement.rotation_degrees);
        mark_mask(
            &mut occupied,
            placement.x,
            placement.y,
            &mask,
            frames[placement.frame - 1].width(),
        );
    }
    if let Some((x, y, angle, index)) = candidate {
        let mask = rotate(&frames[index], angle);
        mark_mask(&mut occupied, x, y, &mask, frames[index].width());
    }
    occupied.len()
}

fn mark_mask(
    occupied: &mut HashSet<(isize, isize)>,
    x0: isize,
    y0: isize,
    mask: &[Option<u8>],
    width: usize,
) {
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if mask[y * width + x].is_some() {
                occupied.insert((x0 + x as isize, y0 + y as isize));
            }
        }
    }
}
