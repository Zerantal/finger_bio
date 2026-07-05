use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::OnceLock;

use super::skeleton::{skeleton_minutiae_sectors, skeletonize_patch};
use super::{
    BinaryDescriptor, DESCRIPTOR_BITS, DescriptorMode, Feature, PATCH_RADIUS, PATCH_SIDE,
    SPECTRAL_COEFFICIENTS, axial_angle_delta,
};
use crate::GrayImage;

pub(super) fn sample_bilinear(image: &GrayImage, x: f64, y: f64) -> f64 {
    if x < 0.0 || y < 0.0 || x > (image.width() - 1) as f64 || y > (image.height() - 1) as f64 {
        return 128.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fraction_x = x - x0 as f64;
    let fraction_y = y - y0 as f64;
    let pixels = image.pixels();
    let top = f64::from(pixels[y0 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(pixels[y0 * image.width() + x1]) * fraction_x;
    let bottom = f64::from(pixels[y1 * image.width() + x0]) * (1.0 - fraction_x)
        + f64::from(pixels[y1 * image.width() + x1]) * fraction_x;
    top * (1.0 - fraction_y) + bottom * fraction_y
}

pub(super) fn sample_oriented_patch(image: &GrayImage, x: usize, y: usize, angle: f64) -> Vec<f64> {
    let cosine = angle.cos();
    let sine = angle.sin();
    let mut values = Vec::with_capacity(PATCH_SIDE * PATCH_SIDE);
    for patch_y in -PATCH_RADIUS..=PATCH_RADIUS {
        for patch_x in -PATCH_RADIUS..=PATCH_RADIUS {
            let patch_x = patch_x as f64;
            let patch_y = patch_y as f64;
            let sample_x = x as f64 + patch_x * cosine - patch_y * sine;
            let sample_y = y as f64 + patch_x * sine + patch_y * cosine;
            values.push(sample_bilinear(image, sample_x, sample_y));
        }
    }
    values
}

fn normalized_patch(values: &[f64]) -> (Vec<f64>, f64) {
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

fn descriptor_pairs(count: usize) -> Vec<(usize, usize)> {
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

fn random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(DESCRIPTOR_BITS))
}

fn hybrid_random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(128))
}

fn structural_random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(80))
}

fn cell_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| {
        let cells = 5_usize;
        let mut pairs = Vec::with_capacity(96);
        'outer: for separation in (1..cells).rev() {
            for first_y in 0..cells {
                for first_x in 0..cells {
                    let first = first_y * cells + first_x;
                    for second_y in 0..cells {
                        for second_x in 0..cells {
                            let second = second_y * cells + second_x;
                            if first >= second {
                                continue;
                            }
                            let dx = first_x.abs_diff(second_x);
                            let dy = first_y.abs_diff(second_y);
                            if dx * dx + dy * dy >= separation * separation {
                                pairs.push((first, second));
                                if pairs.len() >= 96 {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs
    })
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

fn descriptor_from_patch(values: &[f64], mode: DescriptorMode) -> (BinaryDescriptor, f64) {
    let (normalized, stddev) = normalized_patch(values);
    let mut bits = Vec::with_capacity(DESCRIPTOR_BITS);
    if matches!(mode, DescriptorMode::Random | DescriptorMode::Context) {
        bits.extend(
            random_pairs()
                .iter()
                .map(|(first, second)| normalized[*first] >= normalized[*second]),
        );
        return (BinaryDescriptor::from_bits(&bits), stddev);
    }

    if mode == DescriptorMode::Structural {
        bits.extend(
            structural_random_pairs()
                .iter()
                .map(|(first, second)| normalized[*first] >= normalized[*second]),
        );
        let signals = structural_signals(&normalized);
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
        return (BinaryDescriptor::from_bits(&bits), stddev);
    }

    if mode == DescriptorMode::Hybrid {
        bits.extend(
            hybrid_random_pairs()
                .iter()
                .map(|(first, second)| normalized[*first] >= normalized[*second]),
        );
    }
    let (cell_means, cell_gradients) = patch_cell_stats(&normalized);
    bits.extend(
        cell_pairs()
            .iter()
            .map(|(first, second)| cell_means[*first] >= cell_means[*second]),
    );
    bits.extend(
        cell_pairs()[..48]
            .iter()
            .map(|(first, second)| cell_gradients[*first] >= cell_gradients[*second]),
    );

    let ring_mean = cell_means
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != 12)
        .map(|(_, value)| value)
        .sum::<f64>()
        / 24.0;
    let gradient_ring_mean = cell_gradients
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != 12)
        .map(|(_, value)| value)
        .sum::<f64>()
        / 24.0;
    bits.push(cell_means[12] >= ring_mean);
    bits.push(cell_gradients[12] >= gradient_ring_mean);

    let fill_pairs = if mode == DescriptorMode::Profile {
        random_pairs()
    } else {
        &random_pairs()[128..]
    };
    for (first, second) in fill_pairs {
        if bits.len() >= DESCRIPTOR_BITS {
            break;
        }
        bits.push(normalized[*first] >= normalized[*second]);
    }
    bits.truncate(DESCRIPTOR_BITS);
    (BinaryDescriptor::from_bits(&bits), stddev)
}

fn patch_cell_stats(normalized: &[f64]) -> (Vec<f64>, Vec<f64>) {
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

pub(super) fn canonical_descriptor(
    image: &GrayImage,
    x: usize,
    y: usize,
    angle: f64,
    mode: DescriptorMode,
) -> (BinaryDescriptor, f64) {
    let first_patch = sample_oriented_patch(image, x, y, angle);
    let second_patch = sample_oriented_patch(image, x, y, angle + PI);
    let first = descriptor_from_patch(&first_patch, mode);
    let second = descriptor_from_patch(&second_patch, mode);
    match first.0.cmp(&second.0) {
        Ordering::Less | Ordering::Equal => first,
        Ordering::Greater => second,
    }
}

pub(super) fn spectral_descriptor_from_patch(values: &[f64]) -> Vec<f64> {
    let (normalized, _) = normalized_patch(values);
    let mut windowed = Vec::with_capacity(PATCH_SIDE * PATCH_SIDE);
    for y in 0..PATCH_SIDE {
        let window_y = 0.5 - 0.5 * (2.0 * PI * y as f64 / (PATCH_SIDE - 1) as f64).cos();
        for x in 0..PATCH_SIDE {
            let window_x = 0.5 - 0.5 * (2.0 * PI * x as f64 / (PATCH_SIDE - 1) as f64).cos();
            windowed.push(normalized[y * PATCH_SIDE + x] * window_x * window_y);
        }
    }

    let mut descriptor = Vec::with_capacity(SPECTRAL_COEFFICIENTS.pow(2) - 1);
    for vertical_frequency in 0..SPECTRAL_COEFFICIENTS {
        let vertical_scale = if vertical_frequency == 0 {
            (1.0 / PATCH_SIDE as f64).sqrt()
        } else {
            (2.0 / PATCH_SIDE as f64).sqrt()
        };
        for horizontal_frequency in 0..SPECTRAL_COEFFICIENTS {
            if horizontal_frequency == 0 && vertical_frequency == 0 {
                continue;
            }
            let horizontal_scale = if horizontal_frequency == 0 {
                (1.0 / PATCH_SIDE as f64).sqrt()
            } else {
                (2.0 / PATCH_SIDE as f64).sqrt()
            };
            let mut total = 0.0;
            for y in 0..PATCH_SIDE {
                let row = y * PATCH_SIDE;
                let vertical_basis = (PI * (2 * y + 1) as f64 * vertical_frequency as f64
                    / (2.0 * PATCH_SIDE as f64))
                    .cos();
                for x in 0..PATCH_SIDE {
                    let horizontal_basis = (PI * (2 * x + 1) as f64 * horizontal_frequency as f64
                        / (2.0 * PATCH_SIDE as f64))
                        .cos();
                    total += windowed[row + x] * horizontal_basis * vertical_basis;
                }
            }
            descriptor.push((horizontal_scale * vertical_scale * total).abs().ln_1p());
        }
    }
    let norm = descriptor
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if norm <= 1.0e-9 {
        descriptor.fill(0.0);
    } else {
        for value in &mut descriptor {
            *value /= norm;
        }
    }
    descriptor
}

pub(super) fn append_context_descriptors(features: &mut [Feature]) {
    let contexts: Vec<_> = features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            let first = context_descriptor_for_angle(features, index, feature.angle);
            let second = context_descriptor_for_angle(features, index, feature.angle + PI);
            first.min(second)
        })
        .collect();
    for (feature, context) in features.iter_mut().zip(contexts) {
        feature.descriptor.append(&context);
    }
}

fn context_descriptor_for_angle(
    features: &[Feature],
    index: usize,
    base_angle: f64,
) -> BinaryDescriptor {
    let feature = &features[index];
    let mut occupancy = [0_u8; 24];
    let mut strong = [0_u8; 24];
    let mut orientation = [0_u8; 16];
    let mut neighbors: Vec<_> = features
        .iter()
        .enumerate()
        .filter_map(|(other_index, other)| {
            if other_index == index {
                return None;
            }
            let dx = other.x as f64 - feature.x as f64;
            let dy = other.y as f64 - feature.y as f64;
            let distance = dx.hypot(dy);
            (4.0..=40.0)
                .contains(&distance)
                .then_some((distance, dx, dy, other))
        })
        .collect();
    neighbors.sort_by(|left, right| left.0.total_cmp(&right.0));

    for (distance, dx, dy, other) in neighbors.into_iter().take(10) {
        let ring = if distance <= 13.0 {
            0
        } else if distance <= 26.0 {
            1
        } else {
            2
        };
        let theta = (dy.atan2(dx) - base_angle).rem_euclid(2.0 * PI);
        let sector = ((theta * 8.0 / (2.0 * PI)) as usize).min(7);
        occupancy[ring * 8 + sector] = 1;
        if other.response >= feature.response * 0.75 {
            strong[ring * 8 + sector] = 1;
        }
        let delta = axial_angle_delta(other.angle, feature.angle);
        let orientation_bin = ((delta * 4.0 / (PI / 2.0)) as usize).min(3);
        let slot = (ring % 2) * 8 + sector;
        orientation[slot] = orientation[slot].max((orientation_bin + 1) as u8);
    }

    let mut bits = Vec::with_capacity(80);
    bits.extend(occupancy.into_iter().map(|value| value != 0));
    bits.extend(strong.into_iter().map(|value| value != 0));
    for value in orientation {
        bits.push(value & 1 != 0);
        bits.push(value & 2 != 0);
    }
    BinaryDescriptor::from_bits(&bits[..80])
}
