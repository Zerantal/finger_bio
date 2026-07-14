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
pub(super) fn draw_rgb_circle_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    center_x: f64,
    center_y: f64,
    radius: f64,
    line_width: usize,
    color: [u8; 3],
) {
    const SEGMENTS: usize = 48;
    let mut previous_x = center_x + radius;
    let mut previous_y = center_y;
    for segment in 1..=SEGMENTS {
        let angle = std::f64::consts::TAU * segment as f64 / SEGMENTS as f64;
        let x = center_x + radius * angle.cos();
        let y = center_y + radius * angle.sin();
        draw_rgb_line_fine(
            pixels, width, height, previous_x, previous_y, x, y, line_width, color,
        );
        previous_x = x;
        previous_y = y;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_filled_rgb_circle_fine(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    center_x: f64,
    center_y: f64,
    radius: f64,
    color: [u8; 3],
) {
    let min_x = (center_x - radius).floor().max(0.0) as usize;
    let max_x = (center_x + radius).ceil().min((width - 1) as f64) as usize;
    let min_y = (center_y - radius).floor().max(0.0) as usize;
    let max_y = (center_y + radius).ceil().min((height - 1) as f64) as usize;
    let radius_sq = radius * radius;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let dx = x as f64 + 0.5 - center_x;
            let dy = y as f64 + 0.5 - center_y;
            if dx * dx + dy * dy <= radius_sq {
                let index = (y * width + x) * 3;
                if index + 2 < pixels.len() {
                    pixels[index..index + 3].copy_from_slice(&color);
                }
            }
        }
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

#[allow(clippy::too_many_arguments)]
pub(super) fn fill_rect_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    rect_width: usize,
    rect_height: usize,
    color: [u8; 3],
) {
    let end_y = (y + rect_height).min(height);
    let end_x = (x + rect_width).min(width);
    for yy in y..end_y {
        for xx in x..end_x {
            let index = (yy * width + xx) * 3;
            pixels[index..index + 3].copy_from_slice(&color);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_wrapped_centered_text_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    max_width: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let max_chars = (max_width / (6 * scale)).max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        let proposed_len = if current.is_empty() {
            word.len()
        } else {
            current.len() + 1 + word.len()
        };
        if proposed_len > max_chars && !current.is_empty() {
            lines.push(current);
            current = word.to_owned();
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    for (index, line) in lines.iter().take(3).enumerate() {
        let line_width = text_width(line, scale);
        let line_x = x + max_width.saturating_sub(line_width) / 2;
        draw_text_rgb(
            pixels,
            width,
            height,
            line_x,
            y + index * 8 * scale,
            line,
            scale,
            color,
        );
    }
}

pub(super) fn draw_text_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    text: &str,
    scale: usize,
    color: [u8; 3],
) {
    let mut cursor = x;
    for character in text.chars() {
        draw_char_rgb(pixels, width, height, cursor, y, character, scale, color);
        cursor += 6 * scale;
    }
}

fn draw_char_rgb(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    character: char,
    scale: usize,
    color: [u8; 3],
) {
    for (glyph_y, row) in glyph_5x7(character).iter().enumerate() {
        for glyph_x in 0..5 {
            if row & (1 << (4 - glyph_x)) != 0 {
                fill_rect_rgb(
                    pixels,
                    width,
                    height,
                    x + glyph_x * scale,
                    y + glyph_y * scale,
                    scale,
                    scale,
                    color,
                );
            }
        }
    }
}

fn text_width(text: &str, scale: usize) -> usize {
    text.chars().count().saturating_mul(6).saturating_sub(1) * scale
}

fn glyph_5x7(character: char) -> [u8; 7] {
    match character.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b00110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        ' ' => [0; 7],
        _ => [0b11111, 0b00001, 0b00010, 0b00100, 0b00100, 0, 0b00100],
    }
}
