use std::path::{Path, PathBuf};

use clap::Args;

use finger_bio_core::GrayImage;

use super::*;

#[derive(Clone, Debug, Args)]
pub struct CoverageAnalyzeArgs {
    /// Capture directories or explicit raw/PGM frame paths.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = FrameDescriptorChoice::Hybrid)]
    descriptor_mode: FrameDescriptorChoice,
    #[arg(long, default_value_t = 20_000)]
    target_pixels: usize,
    #[arg(long, default_value_t = 40)]
    min_spread95: usize,
}

#[derive(Clone, Copy)]
struct FrameStats {
    minimum: u8,
    maximum: u8,
    p05: u8,
    p95: u8,
    spread95: u8,
    mean: f64,
}

#[derive(Clone, Copy)]
struct Match {
    score: f64,
    dx: isize,
    dy: isize,
    angle_degrees: f64,
    overlap: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub(super) order: usize,
    pub(super) frame: usize,
    parent: Option<usize>,
    score: f64,
    pub(super) x: isize,
    pub(super) y: isize,
    pub(super) rotation_degrees: f64,
    dx: isize,
    dy: isize,
    overlap: usize,
    unique_pixels: usize,
    coverage_score: f64,
}

pub fn run_coverage_analyze_command(arguments: &CoverageAnalyzeArgs) -> AppResult<()> {
    let frame_paths = discover_frame_paths(&arguments.inputs)?;
    let output_dir = resolve_output_dir(&arguments.inputs, arguments.output_dir.as_deref())?;
    fs::create_dir_all(&output_dir)?;
    let frames = load_frames(
        &frame_paths,
        feature_config_for_descriptor(arguments.descriptor_mode),
    )?;
    write_coverage_analysis(
        &frames,
        &output_dir,
        arguments.target_pixels,
        arguments.min_spread95,
    )?;
    println!(
        "analyzed {} frame(s) into {}",
        frames.len(),
        output_dir.display()
    );
    println!(
        "wrote {}",
        output_dir.join("coverage-contact-sheet.pgm").display()
    );
    println!("wrote {}", output_dir.join("coverage-mosaic.pgm").display());
    println!(
        "wrote {}",
        output_dir.join("coverage-placements.csv").display()
    );
    println!("wrote {}", output_dir.join("coverage-report.txt").display());
    Ok(())
}

fn write_coverage_analysis(
    frames: &[FrameInput],
    output_dir: &Path,
    target_pixels: usize,
    min_spread95: usize,
) -> AppResult<()> {
    let stats: Vec<_> = frames
        .iter()
        .map(|frame| frame_stats(frame.raw.pixels()))
        .collect();
    let usable_indexes: Vec<_> = stats
        .iter()
        .enumerate()
        .filter_map(|(index, stats)| (usize::from(stats.spread95) >= min_spread95).then_some(index))
        .collect();
    if usable_indexes.is_empty() {
        return Err("no usable frames after quality filtering".into());
    }

    let normalized: Vec<_> = usable_indexes
        .iter()
        .map(|index| normalize(frames[*index].raw.pixels(), 0.01, 0.99))
        .collect();
    let edges: Vec<_> = normalized
        .iter()
        .map(|image| edge_image(image, WIDTH, HEIGHT))
        .collect();
    let (sheet, _, _) = contact_sheet(&normalized, 5)?;
    sheet.save_pgm(output_dir.join("coverage-contact-sheet.pgm"))?;

    let mut placements = vec![Placement {
        order: 1,
        frame: usable_indexes[0] + 1,
        parent: None,
        score: 1.0,
        x: 0,
        y: 0,
        rotation_degrees: 0.0,
        dx: 0,
        dy: 0,
        overlap: FRAME_PIXELS,
        unique_pixels: FRAME_PIXELS,
        coverage_score: (FRAME_PIXELS as f64 * 100.0 / target_pixels as f64).min(100.0),
    }];
    let mut placed_local = vec![false; normalized.len()];
    placed_local[0] = true;
    let mut matches = vec![
        vec![
            Match {
                score: -1.0,
                dx: 0,
                dy: 0,
                angle_degrees: 0.0,
                overlap: 0,
            };
            normalized.len()
        ];
        normalized.len()
    ];
    for parent in 0..normalized.len() {
        for child in 0..normalized.len() {
            if parent != child {
                matches[parent][child] = best_match(&edges[parent], &edges[child], 4);
            }
        }
    }

    while placed_local.iter().any(|placed| !placed) {
        let mut best: Option<(Match, usize, usize, isize, isize)> = None;
        for parent_local in 0..normalized.len() {
            if !placed_local[parent_local] {
                continue;
            }
            let parent_frame = usable_indexes[parent_local] + 1;
            let parent_placement = placements
                .iter()
                .find(|placement| placement.frame == parent_frame)
                .copied()
                .unwrap();
            for child_local in 0..normalized.len() {
                if placed_local[child_local] {
                    continue;
                }
                let candidate = matches[parent_local][child_local];
                let x = parent_placement.x + candidate.dx;
                let y = parent_placement.y + candidate.dy;
                if best.is_none_or(|(current, _, _, _, _)| candidate.score > current.score) {
                    best = Some((candidate, parent_local, child_local, x, y));
                }
            }
        }
        let Some((best_match, parent_local, child_local, x, y)) = best else {
            break;
        };
        let unique_pixels = unique_area(
            &placements,
            Some((x, y, best_match.angle_degrees, child_local)),
            &normalized,
        );
        placements.push(Placement {
            order: placements.len() + 1,
            frame: usable_indexes[child_local] + 1,
            parent: Some(usable_indexes[parent_local] + 1),
            score: best_match.score,
            x,
            y,
            rotation_degrees: best_match.angle_degrees,
            dx: best_match.dx,
            dy: best_match.dy,
            overlap: best_match.overlap,
            unique_pixels,
            coverage_score: (unique_pixels as f64 * 100.0 / target_pixels as f64).min(100.0),
        });
        placed_local[child_local] = true;
    }

    let (mosaic, mosaic_w, mosaic_h, occupied_pixels) =
        compose_mosaic_with_occupied(&normalized, None, &placements)?;
    mosaic.save_pgm(output_dir.join("coverage-mosaic.pgm"))?;
    let normalized_frames = usable_indexes
        .iter()
        .map(|index| frames[*index].normalized.clone())
        .collect::<Vec<_>>();
    let gabor_frames = usable_indexes
        .iter()
        .map(|index| frames[*index].gabor.clone())
        .collect::<Vec<_>>();
    let foreground_frames = usable_indexes
        .iter()
        .map(|index| frames[*index].foreground.clone())
        .collect::<Vec<_>>();
    compose_mosaic_with_occupied(&normalized_frames, Some(&foreground_frames), &placements)?
        .0
        .save_pgm(output_dir.join("coverage-mosaic-normalized.pgm"))?;
    compose_mosaic_with_occupied(&gabor_frames, Some(&foreground_frames), &placements)?
        .0
        .save_pgm(output_dir.join("coverage-mosaic-gabor.pgm"))?;
    write_coverage_csv(output_dir, frames, &stats, &placements)?;
    let report = format!(
        "FT9201 coverage report\n\ninput_frames: {}\nusable_frames: {}\nmin_spread95: {}\ntarget_pixels: {}\nmosaic_size: {}x{}\noccupied_pixels: {}\nfinal_coverage_score: {:.1}\n\nThis mosaic is diagnostic. It uses edge-image normalized correlation over\nsmall partial fingerprint patches and should not be treated as a secure\nmatcher or proof of exact physical placement.\n",
        frames.len(),
        placements.len(),
        min_spread95,
        target_pixels,
        mosaic_w,
        mosaic_h,
        occupied_pixels,
        placements
            .last()
            .map_or(0.0, |placement| placement.coverage_score)
    );
    fs::write(output_dir.join("coverage-report.txt"), report)?;
    Ok(())
}

fn write_coverage_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    stats: &[FrameStats],
    placements: &[Placement],
) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("coverage-placements.csv"))?;
    writer.write_record([
        "frame",
        "raw",
        "usable",
        "placement_order",
        "parent",
        "score",
        "x",
        "y",
        "rotation_deg",
        "dx_from_parent",
        "dy_from_parent",
        "overlap_pixels",
        "unique_pixels",
        "coverage_score",
        "min",
        "max",
        "p05",
        "p95",
        "spread95",
        "mean",
    ])?;
    for (index, frame) in frames.iter().enumerate() {
        let placement = placements
            .iter()
            .find(|placement| placement.frame == index + 1);
        let stats = stats[index];
        writer.write_record([
            (index + 1).to_string(),
            frame
                .path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("")
                .to_owned(),
            yes_no(placement.is_some()).to_owned(),
            placement.map_or(String::new(), |placement| placement.order.to_string()),
            placement
                .and_then(|placement| placement.parent.map(|value| value.to_string()))
                .unwrap_or_default(),
            placement
                .map(|placement| format!("{:.4}", placement.score))
                .unwrap_or_default(),
            placement
                .map(|placement| placement.x.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.y.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| format!("{:.1}", placement.rotation_degrees))
                .unwrap_or_default(),
            placement
                .map(|placement| placement.dx.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.dy.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.overlap.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| placement.unique_pixels.to_string())
                .unwrap_or_default(),
            placement
                .map(|placement| format!("{:.1}", placement.coverage_score))
                .unwrap_or_default(),
            stats.minimum.to_string(),
            stats.maximum.to_string(),
            stats.p05.to_string(),
            stats.p95.to_string(),
            stats.spread95.to_string(),
            format!("{:.2}", stats.mean),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn frame_stats(frame: &[u8]) -> FrameStats {
    let mut ordered = frame.to_vec();
    ordered.sort_unstable();
    let p05 = percentile(&ordered, 0.05);
    let p95 = percentile(&ordered, 0.95);
    FrameStats {
        minimum: ordered[0],
        maximum: ordered[ordered.len() - 1],
        p05,
        p95,
        spread95: p95.saturating_sub(p05),
        mean: frame.iter().map(|value| f64::from(*value)).sum::<f64>() / frame.len() as f64,
    }
}

fn percentile(sorted_values: &[u8], percent: f64) -> u8 {
    let index = ((sorted_values.len() - 1) as f64 * percent).floor() as usize;
    sorted_values[index.min(sorted_values.len() - 1)]
}

pub(super) fn normalize(pixels: &[u8], low_percent: f64, high_percent: f64) -> GrayImage {
    let mut ordered = pixels.to_vec();
    ordered.sort_unstable();
    let low = percentile(&ordered, low_percent);
    let high = percentile(&ordered, high_percent);
    let scaled = if high <= low {
        pixels.to_vec()
    } else {
        pixels
            .iter()
            .map(|value| {
                let scaled =
                    (i32::from(*value) - i32::from(low)) * 255 / (i32::from(high) - i32::from(low));
                scaled.clamp(0, 255) as u8
            })
            .collect()
    };
    GrayImage::new(FT9201_IMAGE_DIMENSIONS, scaled).unwrap()
}

fn edge_image(image: &GrayImage, width: usize, height: usize) -> GrayImage {
    let mut output = vec![0_u8; width * height];
    for y in 1..height - 1 {
        let row = y * width;
        for x in 1..width - 1 {
            let index = row + x;
            let gx = (i16::from(image.pixels()[index + 1]) - i16::from(image.pixels()[index - 1]))
                .unsigned_abs();
            let gy = (i16::from(image.pixels()[index + width])
                - i16::from(image.pixels()[index - width]))
            .unsigned_abs();
            output[index] = (gx + gy).min(255) as u8;
        }
    }
    GrayImage::new(FT9201_IMAGE_DIMENSIONS, output).unwrap()
}

fn downsample(
    pixels: &[Option<u8>],
    width: usize,
    height: usize,
    factor: usize,
) -> (Vec<Option<u8>>, usize, usize) {
    let out_width = width / factor;
    let out_height = height / factor;
    let mut output = Vec::with_capacity(out_width * out_height);
    for out_y in 0..out_height {
        for out_x in 0..out_width {
            let mut sum = 0_usize;
            let mut count = 0_usize;
            for y in out_y * factor..(out_y + 1) * factor {
                for x in out_x * factor..(out_x + 1) * factor {
                    if let Some(value) = pixels[y * width + x] {
                        sum += usize::from(value);
                        count += 1;
                    }
                }
            }
            output.push(if count > 0 {
                Some((sum / count) as u8)
            } else {
                None
            });
        }
    }
    (output, out_width, out_height)
}

fn ncc_at(
    first: &[Option<u8>],
    second: &[Option<u8>],
    width: usize,
    height: usize,
    dx: isize,
    dy: isize,
) -> (f64, usize) {
    let mut pairs = Vec::new();
    for y in 0..height as isize {
        let second_y = y - dy;
        if second_y < 0 || second_y >= height as isize {
            continue;
        }
        for x in 0..width as isize {
            let second_x = x - dx;
            if second_x < 0 || second_x >= width as isize {
                continue;
            }
            let first_value = first[y as usize * width + x as usize];
            let second_value = second[second_y as usize * width + second_x as usize];
            if let (Some(first_value), Some(second_value)) = (first_value, second_value) {
                pairs.push((f64::from(first_value), f64::from(second_value)));
            }
        }
    }
    if pairs.len() < 40 {
        return (-1.0, pairs.len());
    }
    let pair_count = pairs.len();
    let first_mean = pairs.iter().map(|(first, _)| *first).sum::<f64>() / pair_count as f64;
    let second_mean = pairs.iter().map(|(_, second)| *second).sum::<f64>() / pair_count as f64;
    let mut numerator = 0.0;
    let mut first_denom = 0.0;
    let mut second_denom = 0.0;
    for (first, second) in &pairs {
        let first_centered = *first - first_mean;
        let second_centered = *second - second_mean;
        numerator += first_centered * second_centered;
        first_denom += first_centered * first_centered;
        second_denom += second_centered * second_centered;
    }
    if first_denom <= 0.0 || second_denom <= 0.0 {
        return (-1.0, pair_count);
    }
    (numerator / (first_denom * second_denom).sqrt(), pair_count)
}

fn best_match(first: &GrayImage, second: &GrayImage, factor: usize) -> Match {
    let first_pixels: Vec<_> = first.pixels().iter().copied().map(Some).collect();
    let (first_ds, ds_width, ds_height) = downsample(&first_pixels, WIDTH, HEIGHT, factor);
    let mut best = Match {
        score: -1.0,
        dx: 0,
        dy: 0,
        angle_degrees: 0.0,
        overlap: 0,
    };
    for angle in [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0] {
        let rotated = rotate(second, angle);
        let (second_ds, _, _) = downsample(&rotated, WIDTH, HEIGHT, factor);
        for dy in (-((ds_height as isize) - 8))..=(ds_height as isize - 7) {
            for dx in (-((ds_width as isize) - 8))..=(ds_width as isize - 7) {
                let (score, overlap) = ncc_at(&first_ds, &second_ds, ds_width, ds_height, dx, dy);
                if score > best.score {
                    best = Match {
                        score,
                        dx: dx * factor as isize,
                        dy: dy * factor as isize,
                        angle_degrees: angle,
                        overlap: overlap * factor * factor,
                    };
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_stats_reports_spread95() {
        let mut pixels = vec![10; FRAME_PIXELS];
        pixels[0] = 0;
        pixels[FRAME_PIXELS - 1] = 250;
        let stats = frame_stats(&pixels);
        assert_eq!(stats.minimum, 0);
        assert_eq!(stats.maximum, 250);
        assert_eq!(stats.p05, 10);
        assert_eq!(stats.p95, 10);
        assert_eq!(stats.spread95, 0);
    }
}
