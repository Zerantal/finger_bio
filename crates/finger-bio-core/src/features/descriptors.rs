use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::OnceLock;

use super::structural_patch::{
    descriptor_pairs, normalized_patch, patch_cell_stats, structural_descriptor_from_normalized,
};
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

fn random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(DESCRIPTOR_BITS))
}

fn hybrid_random_pairs() -> &'static [(usize, usize)] {
    static PAIRS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    PAIRS.get_or_init(|| descriptor_pairs(128))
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
        return (structural_descriptor_from_normalized(&normalized), stddev);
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
