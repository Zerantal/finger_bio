use crate::{GrayImage, sample_bilinear_or};

pub(super) struct RidgeEvidence {
    pub(super) hard_ridge: Vec<bool>,
    #[allow(dead_code)]
    pub(super) relaxed_ridge: Vec<bool>,
    pub(super) uncertain: Vec<bool>,
    #[allow(dead_code)]
    pub(super) hard_ridge_threshold: u8,
    #[allow(dead_code)]
    pub(super) relaxed_ridge_threshold: u8,
    #[allow(dead_code)]
    pub(super) hard_valley_threshold: u8,
}

pub(super) fn gabor_ridge_evidence(
    gabor: &GrayImage,
    ridge_coherence: Option<&[f64]>,
) -> RidgeEvidence {
    let split = gabor_otsu_threshold(gabor);
    let (dark_sum, dark_count, light_sum, light_count) = gabor.pixels().iter().fold(
        (0_u64, 0_u64, 0_u64, 0_u64),
        |(dark_sum, dark_count, light_sum, light_count), pixel| {
            if *pixel <= split {
                (
                    dark_sum + u64::from(*pixel),
                    dark_count + 1,
                    light_sum,
                    light_count,
                )
            } else {
                (
                    dark_sum,
                    dark_count,
                    light_sum + u64::from(*pixel),
                    light_count + 1,
                )
            }
        },
    );
    let dark_mean = if dark_count == 0 {
        0.0
    } else {
        dark_sum as f64 / dark_count as f64
    };
    let light_mean = if light_count == 0 {
        255.0
    } else {
        light_sum as f64 / light_count as f64
    };
    // Use only the darkest part of the dark class as hard ridge evidence and
    // the lightest part of the light class as hard valley evidence. Everything
    // between them is deliberately censored from hard topology.
    let hard_ridge_threshold = (dark_mean + 0.35 * (f64::from(split) - dark_mean)).round() as u8;
    let hard_valley_threshold = (light_mean - 0.35 * (light_mean - f64::from(split))).round() as u8;
    let hard_ridge = gabor
        .pixels()
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            *pixel <= hard_ridge_threshold
                && ridge_coherence.is_none_or(|coherence| coherence[index] >= 0.08)
        })
        .collect::<Vec<_>>();
    let relaxed_ridge_threshold = split;
    let relaxed_ridge = gabor
        .pixels()
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            *pixel <= relaxed_ridge_threshold
                && ridge_coherence.is_none_or(|coherence| coherence[index] >= 0.04)
        })
        .collect::<Vec<_>>();
    let uncertain = gabor
        .pixels()
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            (*pixel > hard_ridge_threshold && *pixel < hard_valley_threshold)
                || (*pixel <= hard_ridge_threshold
                    && ridge_coherence.is_some_and(|coherence| coherence[index] < 0.08))
        })
        .collect::<Vec<_>>();
    RidgeEvidence {
        hard_ridge,
        relaxed_ridge,
        uncertain,
        hard_ridge_threshold,
        relaxed_ridge_threshold,
        hard_valley_threshold,
    }
}

fn gabor_otsu_threshold(gabor: &GrayImage) -> u8 {
    let mut histogram = [0_u64; 256];
    for &pixel in gabor.pixels() {
        histogram[pixel as usize] += 1;
    }
    let sample_count = gabor.pixels().len() as u64;
    if sample_count == 0 {
        return 127;
    }

    // Otsu's threshold is appropriate here because the Gabor response is
    // deliberately close to bimodal: dark ridge responses and light valleys.
    let total_sum = histogram
        .iter()
        .enumerate()
        .map(|(value, count)| value as f64 * *count as f64)
        .sum::<f64>();
    let mut background_count = 0_u64;
    let mut background_sum = 0.0;
    let mut best_variance = -1.0;
    let mut best_threshold = 127_u8;
    for threshold in 0..=254_u8 {
        let count = histogram[threshold as usize];
        background_count += count;
        background_sum += f64::from(threshold) * count as f64;
        let foreground_count = sample_count - background_count;
        if background_count == 0 || foreground_count == 0 {
            continue;
        }
        let background_mean = background_sum / background_count as f64;
        let foreground_mean = (total_sum - background_sum) / foreground_count as f64;
        let between_variance = background_count as f64
            * foreground_count as f64
            * (background_mean - foreground_mean).powi(2);
        if between_variance > best_variance {
            best_variance = between_variance;
            best_threshold = threshold;
        }
    }
    best_threshold
}

pub(super) fn ridge_center_candidates(
    gabor: &GrayImage,
    ridge_orientation: &[f64],
    ridge_coherence: &[f64],
    hard_ridge: &[bool],
) -> Vec<bool> {
    let width = gabor.width();
    let height = gabor.height();
    let mut centers = vec![false; width * height];
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            if !hard_ridge[index] || ridge_coherence[index] < 0.08 {
                continue;
            }
            let angle = ridge_orientation[index];
            let center = sample_bilinear_or(gabor, x as f64, y as f64, 128.0);
            let normal_dx = -angle.sin();
            let normal_dy = angle.cos();
            let left = sample_bilinear_or(
                gabor,
                x as f64 + normal_dx * 1.5,
                y as f64 + normal_dy * 1.5,
                128.0,
            );
            let right = sample_bilinear_or(
                gabor,
                x as f64 - normal_dx * 1.5,
                y as f64 - normal_dy * 1.5,
                128.0,
            );
            let contrast = 0.5 * (left + right) - center;
            if center <= left + 3.0 && center <= right + 3.0 && contrast >= 2.0 {
                centers[index] = true;
            }
        }
    }
    centers
}
