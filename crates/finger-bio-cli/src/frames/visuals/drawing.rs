#[allow(clippy::too_many_arguments)]
pub(super) fn draw_cross_rgb_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    radius: f64,
    line_width: usize,
    color: [u8; 3],
) {
    draw_rgb_line_fine(
        pixels,
        width,
        height,
        x - radius,
        y,
        x + radius,
        y,
        line_width,
        color,
    );
    draw_rgb_line_fine(
        pixels,
        width,
        height,
        x,
        y - radius,
        x,
        y + radius,
        line_width,
        color,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_rgb_arrow_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    line_width: usize,
    color: [u8; 3],
) {
    draw_rgb_line_fine(pixels, width, height, x0, y0, x1, y1, line_width, color);
    let angle = (y1 - y0).atan2(x1 - x0);
    let head = 5.0 + line_width as f64;
    for offset in [150.0_f64.to_radians(), -150.0_f64.to_radians()] {
        draw_rgb_line_fine(
            pixels,
            width,
            height,
            x1,
            y1,
            x1 + (angle + offset).cos() * head,
            y1 + (angle + offset).sin() * head,
            line_width,
            color,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_rgb_line_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    line_width: usize,
    color: [u8; 3],
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize;
    let radius = (line_width as isize - 1) / 2;
    for step in 0..=steps.max(1) {
        let fraction = step as f64 / steps.max(1) as f64;
        let x = (x0 + (x1 - x0) * fraction).round() as isize;
        let y = (y0 + (y1 - y0) * fraction).round() as isize;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                set_rgb(pixels, width, height, x + dx, y + dy, color);
            }
        }
    }
}

fn set_rgb(pixels: &mut [u8], width: usize, height: usize, x: isize, y: isize, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
        let index = (y as usize * width + x as usize) * 3;
        pixels[index..index + 3].copy_from_slice(&color);
    }
}

pub(super) fn paste_rgb_tile(
    output: &mut [u8],
    output_width: usize,
    tile_width: usize,
    tile_height: usize,
    tile: &[u8],
    offset_x: usize,
    offset_y: usize,
) {
    for y in 0..tile_height {
        let output_start = ((offset_y + y) * output_width + offset_x) * 3;
        let tile_start = y * tile_width * 3;
        output[output_start..output_start + tile_width * 3]
            .copy_from_slice(&tile[tile_start..tile_start + tile_width * 3]);
    }
}
