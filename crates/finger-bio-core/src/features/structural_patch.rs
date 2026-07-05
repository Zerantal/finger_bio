use std::sync::OnceLock;

use super::skeleton::{skeleton_minutiae_sectors, skeletonize_patch};
use super::{BinaryDescriptor, DESCRIPTOR_BITS, PATCH_RADIUS, PATCH_SIDE};

pub(super) fn normalized_patch(values: &[f64]) -> (Vec<f64>, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64;
    let stddev = variance.max(1.0).sqrt();
    (
        values.iter().map(|value| (value - mean) / stddev).collect(),
        stddev,
    )
}

pub(super) fn descriptor_pairs(count: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(count);
    let mut state = 0x5f37_59df_u64;
    let total = PATCH_SIDE * PATCH_SIDE;
    while pairs.len() < count {
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let first = state as usize % total;
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let second = state as usize % total;
        let first_x = first % PATCH_SIDE;
        let first_y = first / PATCH_SIDE;
        let second_x = second % PATCH_SIDE;
        let second_y = second / PATCH_SIDE;
        let dx = first_x.abs_diff(second_x);
        let dy = first_y.abs_diff(second_y);
        if dx * dx + dy * dy >= 16 {
            pairs.push((first, second));
        }
    }
    pairs
}

fn structural_random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(80))
}

fn signal_pairs(total: usize, count: usize, min_separation: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(count);
    let mut state = 0x3141_5926_u64;
    while pairs.len() < count {
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let first = state as usize % total;
        state = (1_103_515_245 * state + 12_345) & 0x7fff_ffff;
        let second = state as usize % total;
        if first == second || first.abs_diff(second) < min_separation {
            continue;
        }
        pairs.push((first, second));
    }
    pairs
}

fn structural_signal_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| signal_pairs(64, 112, 2))
}

pub(super) fn structural_descriptor_from_normalized(normalized: &[f64]) -> BinaryDescriptor {
    let mut bits = Vec::with_capacity(DESCRIPTOR_BITS);
    bits.extend(
        structural_random_pairs()
            .iter()
            .map(|(first, second)| normalized[*first] >= normalized[*second]),
    );
    let signals = structural_signals(normalized);
    bits.extend(
        structural_signal_pairs()
            .iter()
            .map(|(first, second)| signals[*first] >= signals[*second]),
    );
    let cell_mean_average = signals[..25].iter().sum::<f64>() / 25.0;
    bits.extend(
        signals[..25]
            .iter()
            .map(|value| *value >= cell_mean_average),
    );
    let center_average = signals[25..30].iter().sum::<f64>() / 5.0;
    bits.extend(signals[25..30].iter().map(|value| *value >= center_average));
    let spread_average = signals[30..35].iter().sum::<f64>() / 5.0;
    bits.extend(signals[30..35].iter().map(|value| *value >= spread_average));
    let band_transition_average = signals[35..40].iter().sum::<f64>() / 5.0;
    bits.extend(
        signals[35..40]
            .iter()
            .map(|value| *value >= band_transition_average),
    );
    let curvature_average = signals[40..45].iter().sum::<f64>() / 5.0;
    bits.extend(
        signals[40..45]
            .iter()
            .map(|value| *value >= curvature_average),
    );
    let spacing_average = signals[45..48].iter().sum::<f64>() / 3.0;
    bits.extend(
        signals[45..48]
            .iter()
            .map(|value| *value >= spacing_average),
    );
    let ending_average = signals[48..56].iter().sum::<f64>() / 8.0;
    bits.extend(signals[48..56].iter().map(|value| *value >= ending_average));
    let bifurcation_average = signals[56..64].iter().sum::<f64>() / 8.0;
    bits.extend(
        signals[56..64]
            .iter()
            .map(|value| *value >= bifurcation_average),
    );
    debug_assert_eq!(bits.len(), DESCRIPTOR_BITS);
    BinaryDescriptor::from_bits(&bits)
}

pub(super) fn patch_cell_stats(normalized: &[f64]) -> (Vec<f64>, Vec<f64>) {
    const CELLS: usize = 5;
    let mut sums = [0.0; CELLS * CELLS];
    let mut gradient_sums = [0.0; CELLS * CELLS];
    let mut counts = [0_usize; CELLS * CELLS];
    for y in 0..PATCH_SIDE {
        let cell_y = (y * CELLS / PATCH_SIDE).min(CELLS - 1);
        for x in 0..PATCH_SIDE {
            let cell_x = (x * CELLS / PATCH_SIDE).min(CELLS - 1);
            let cell = cell_y * CELLS + cell_x;
            let index = y * PATCH_SIDE + x;
            sums[cell] += normalized[index];
            counts[cell] += 1;
            if x > 0 && x < PATCH_SIDE - 1 && y > 0 && y < PATCH_SIDE - 1 {
                let horizontal = normalized[index + 1] - normalized[index - 1];
                let vertical = normalized[index + PATCH_SIDE] - normalized[index - PATCH_SIDE];
                gradient_sums[cell] += (horizontal * horizontal + vertical * vertical).sqrt();
            }
        }
    }
    let means = sums
        .iter()
        .zip(&counts)
        .map(|(sum, count)| sum / (*count).max(1) as f64)
        .collect();
    let gradient_means = gradient_sums
        .iter()
        .zip(&counts)
        .map(|(sum, count)| sum / (*count).max(1) as f64)
        .collect();
    (means, gradient_means)
}

fn structural_signals(normalized: &[f64]) -> Vec<f64> {
    let (cell_means, _) = patch_cell_stats(normalized);
    let row_darkness = ridge_darkness_profile_rows(normalized);
    let binary = ridge_binary_patch(normalized);
    let skeleton = skeletonize_patch(&binary);
    let band_centers = band_centers_of_darkness(normalized);
    let band_spreads = band_darkness_spreads(normalized, &band_centers);
    let band_transitions = band_crossing_counts(&binary);
    let curvatures = band_center_curvatures(&band_centers);
    let spacing = ridge_spacing_stats(&row_darkness);
    let (endings, bifurcations) = skeleton_minutiae_sectors(&skeleton);

    let mut signals = Vec::with_capacity(64);
    signals.extend(cell_means);
    signals.extend(band_centers);
    signals.extend(band_spreads);
    signals.extend(band_transitions);
    signals.extend(curvatures);
    signals.extend(spacing);
    signals.extend(endings);
    signals.extend(bifurcations);
    signals
}

fn ridge_darkness_profile_rows(normalized: &[f64]) -> Vec<f64> {
    (0..PATCH_SIDE)
        .map(|y| {
            let row = &normalized[y * PATCH_SIDE..(y + 1) * PATCH_SIDE];
            row.iter().map(|value| (-*value).max(0.0)).sum::<f64>() / PATCH_SIDE as f64
        })
        .collect()
}

fn ridge_binary_patch(normalized: &[f64]) -> Vec<bool> {
    normalized.iter().map(|value| *value < 0.0).collect()
}

fn band_centers_of_darkness(normalized: &[f64]) -> Vec<f64> {
    (0..5)
        .map(|band| {
            let x_start = band * PATCH_SIDE / 5;
            let x_end = ((band + 1) * PATCH_SIDE / 5).min(PATCH_SIDE);
            let mut weighted_sum = 0.0;
            let mut total = 0.0;
            for y in 0..PATCH_SIDE {
                for x in x_start..x_end {
                    let darkness = (-normalized[y * PATCH_SIDE + x]).max(0.0);
                    weighted_sum += darkness * y as f64;
                    total += darkness;
                }
            }
            if total <= 1.0e-9 {
                0.0
            } else {
                weighted_sum / total / (PATCH_SIDE - 1) as f64
            }
        })
        .collect()
}

fn band_darkness_spreads(normalized: &[f64], centers: &[f64]) -> Vec<f64> {
    (0..5)
        .map(|band| {
            let x_start = band * PATCH_SIDE / 5;
            let x_end = ((band + 1) * PATCH_SIDE / 5).min(PATCH_SIDE);
            let center = centers[band] * (PATCH_SIDE - 1) as f64;
            let mut variance = 0.0;
            let mut total = 0.0;
            for y in 0..PATCH_SIDE {
                for x in x_start..x_end {
                    let darkness = (-normalized[y * PATCH_SIDE + x]).max(0.0);
                    variance += darkness * (y as f64 - center).powi(2);
                    total += darkness;
                }
            }
            if total <= 1.0e-9 {
                0.0
            } else {
                (variance / total).sqrt() / PATCH_RADIUS as f64
            }
        })
        .collect()
}

fn band_crossing_counts(binary: &[bool]) -> Vec<f64> {
    (0..5)
        .map(|band| {
            let x_start = band * PATCH_SIDE / 5;
            let x_end = ((band + 1) * PATCH_SIDE / 5).min(PATCH_SIDE);
            let mut total = 0.0;
            let mut columns = 0.0;
            for x in x_start..x_end {
                let mut transitions = 0_usize;
                for y in 1..PATCH_SIDE {
                    if binary[y * PATCH_SIDE + x] != binary[(y - 1) * PATCH_SIDE + x] {
                        transitions += 1;
                    }
                }
                total += transitions as f64 / 2.0;
                columns += 1.0;
            }
            if columns == 0.0 { 0.0 } else { total / columns }
        })
        .collect()
}

fn band_center_curvatures(centers: &[f64]) -> Vec<f64> {
    (0..centers.len())
        .map(|index| {
            let left = centers[index.saturating_sub(1)];
            let center = centers[index];
            let right = centers[(index + 1).min(centers.len() - 1)];
            (left - 2.0 * center + right) * 0.5
        })
        .collect()
}

fn ridge_spacing_stats(row_darkness: &[f64]) -> Vec<f64> {
    let mut peaks = Vec::new();
    for index in 1..row_darkness.len() - 1 {
        if row_darkness[index] >= row_darkness[index - 1]
            && row_darkness[index] >= row_darkness[index + 1]
            && row_darkness[index] > 0.05
        {
            peaks.push(index as f64);
        }
    }
    if peaks.len() < 2 {
        return vec![0.0, 0.0, 0.0];
    }
    let spacings: Vec<_> = peaks
        .windows(2)
        .map(|window| window[1] - window[0])
        .collect();
    let mean = spacings.iter().sum::<f64>() / spacings.len() as f64;
    let minimum = spacings.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = spacings.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    vec![
        mean / PATCH_SIDE as f64,
        minimum / PATCH_SIDE as f64,
        maximum / PATCH_SIDE as f64,
    ]
}
