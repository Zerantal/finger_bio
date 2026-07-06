use std::error::Error;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use finger_bio_core::preprocess::{
    gabor_bank_default, local_standardize_default, orientation_and_coherence_default,
    sobel_gradients,
};
use finger_bio_core::{
    DescriptorMode, Feature, FeatureConfig, GrayImage, ImageDimensions, extract_features,
};

mod diff_common;

use diff_common::{
    key_value_usize, parse_dimension, read_f64le, read_key_values, run_python_exporter,
};

const FLOAT_TOLERANCE: f64 = 1.0e-10;

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    if arguments.len() < 2 || arguments.len() > 4 {
        return Err(
            "usage: preprocess-diff <input.raw|input.pgm> <output-dir> [width] [height]".into(),
        );
    }

    let input = PathBuf::from(&arguments[0]);
    let output_dir = PathBuf::from(&arguments[1]);
    let width = parse_dimension(arguments.get(2), 64, "width")?;
    let height = parse_dimension(arguments.get(3), 80, "height")?;
    fs::create_dir_all(&output_dir)?;

    run_python_exporter(
        "export_preprocess_reference.py",
        &[&input, &output_dir],
        width,
        height,
    )?;
    let manifest = read_key_values(&output_dir.join("manifest.txt"))?;
    let dimensions = ImageDimensions {
        width: key_value_usize(&manifest, "width")?,
        height: key_value_usize(&manifest, "height")?,
    };
    let image = GrayImage::load(&input, ImageDimensions { width, height })?;
    if image.dimensions() != dimensions {
        return Err(format!(
            "Python decoded {}x{}, Rust decoded {}x{}",
            dimensions.width,
            dimensions.height,
            image.width(),
            image.height()
        )
        .into());
    }

    let standardized = local_standardize_default(&image);
    let gradients = sobel_gradients(&standardized);
    let orientation = orientation_and_coherence_default(&standardized);
    let gabor = gabor_bank_default(&image)?;

    let mut passed = true;
    println!("stage                         result         detail");
    println!("----------------------------  -------------  ------------------------------");
    passed &= compare_bytes(
        "input",
        image.pixels(),
        &fs::read(output_dir.join("input.raw"))?,
    );
    passed &= compare_bytes(
        "standardized",
        standardized.pixels(),
        &fs::read(output_dir.join("standardized.raw"))?,
    );
    passed &= compare_floats(
        "sobel-x",
        gradients.horizontal(),
        &read_f64le(&output_dir.join("sobel-x.f64le"))?,
        FloatComparison::Ordinary,
    );
    passed &= compare_floats(
        "sobel-y",
        gradients.vertical(),
        &read_f64le(&output_dir.join("sobel-y.f64le"))?,
        FloatComparison::Ordinary,
    );
    passed &= compare_floats(
        "orientation",
        orientation.orientations(),
        &read_f64le(&output_dir.join("orientation.f64le"))?,
        FloatComparison::AxialAngle,
    );
    passed &= compare_floats(
        "coherence",
        orientation.coherence(),
        &read_f64le(&output_dir.join("coherence.f64le"))?,
        FloatComparison::Ordinary,
    );
    passed &= compare_bytes(
        "orientation-gray",
        orientation.orientation_image().pixels(),
        &fs::read(output_dir.join("orientation-gray.raw"))?,
    );
    passed &= compare_bytes(
        "coherence-gray",
        orientation.coherence_image().pixels(),
        &fs::read(output_dir.join("coherence-gray.raw"))?,
    );
    passed &= compare_bytes(
        "gabor",
        gabor.pixels(),
        &fs::read(output_dir.join("gabor.raw"))?,
    );
    for (name, descriptor_mode) in [
        ("random", DescriptorMode::Random),
        ("context", DescriptorMode::Context),
        ("hybrid", DescriptorMode::Hybrid),
        ("profile", DescriptorMode::Profile),
        ("structural", DescriptorMode::Structural),
    ] {
        let extraction = extract_features(
            &image,
            FeatureConfig {
                max_features: 64,
                descriptor_mode,
                ..FeatureConfig::default()
            },
        )?;
        passed &= compare_features(
            &format!("features-{name}"),
            &extraction.features,
            &read_reference_features(&output_dir.join(format!("features-{name}.tsv")))?,
        );
    }

    println!();
    println!("Python reference artifacts: {}", output_dir.display());
    if !passed {
        return Err("preprocessing and feature differential comparison failed".into());
    }
    println!("All preprocessing and feature extraction stages are compatible.");
    Ok(())
}

fn compare_bytes(stage: &str, actual: &[u8], expected: &[u8]) -> bool {
    if actual.len() != expected.len() {
        println!(
            "{stage:<28}  FAILED         length {} != {}",
            actual.len(),
            expected.len()
        );
        return false;
    }
    let mismatches = actual
        .iter()
        .zip(expected)
        .filter(|(left, right)| left != right)
        .count();
    if mismatches == 0 {
        println!("{stage:<28}  exact          {} bytes", actual.len());
        true
    } else {
        println!(
            "{stage:<28}  FAILED         {mismatches}/{} bytes differ",
            actual.len()
        );
        false
    }
}

#[derive(Clone, Copy)]
enum FloatComparison {
    Ordinary,
    AxialAngle,
}

fn compare_floats(
    stage: &str,
    actual: &[f64],
    expected: &[f64],
    comparison: FloatComparison,
) -> bool {
    if actual.len() != expected.len() {
        println!(
            "{stage:<28}  FAILED         length {} != {}",
            actual.len(),
            expected.len()
        );
        return false;
    }
    let mut maximum = 0.0_f64;
    let mut total = 0.0;
    let mut violations = 0_usize;
    for (left, right) in actual.iter().zip(expected) {
        let difference = match comparison {
            FloatComparison::Ordinary => (left - right).abs(),
            FloatComparison::AxialAngle => axial_angle_difference(*left, *right),
        };
        maximum = maximum.max(difference);
        total += difference;
        if difference > FLOAT_TOLERANCE {
            violations += 1;
        }
    }
    let count = u32::try_from(actual.len().max(1)).unwrap_or(u32::MAX);
    let mean = total / f64::from(count);
    if violations == 0 {
        println!("{stage:<28}  compatible     max={maximum:.3e} mean={mean:.3e}");
        true
    } else {
        println!(
            "{stage:<28}  FAILED         {violations} over tolerance; max={maximum:.3e} mean={mean:.3e}"
        );
        false
    }
}

fn axial_angle_difference(left: f64, right: f64) -> f64 {
    ((left - right + PI / 2.0).rem_euclid(PI) - PI / 2.0).abs()
}

#[derive(Debug)]
struct ReferenceFeature {
    x: usize,
    y: usize,
    angle: f64,
    response: f64,
    coherence: f64,
    descriptor: String,
    descriptor_ones: usize,
    descriptor_balance: f64,
    patch_stddev: f64,
    spectral: Vec<f64>,
}

fn read_reference_features(path: &Path) -> Result<Vec<ReferenceFeature>, Box<dyn Error>> {
    fs::read_to_string(path)?
        .lines()
        .enumerate()
        .map(|(line_index, line)| {
            let columns: Vec<_> = line.split('\t').collect();
            if columns.len() != 10 {
                return Err(format!(
                    "{}:{}: expected 10 feature columns, found {}",
                    path.display(),
                    line_index + 1,
                    columns.len()
                )
                .into());
            }
            let spectral = if columns[9].is_empty() {
                Vec::new()
            } else {
                columns[9]
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<f64>, _>>()?
            };
            Ok(ReferenceFeature {
                x: columns[0].parse()?,
                y: columns[1].parse()?,
                angle: columns[2].parse()?,
                response: columns[3].parse()?,
                coherence: columns[4].parse()?,
                descriptor: columns[5].to_owned(),
                descriptor_ones: columns[6].parse()?,
                descriptor_balance: columns[7].parse()?,
                patch_stddev: columns[8].parse()?,
                spectral,
            })
        })
        .collect()
}

fn compare_features(stage: &str, actual: &[Feature], expected: &[ReferenceFeature]) -> bool {
    if actual.len() != expected.len() {
        println!(
            "{stage:<28}  FAILED         feature count {} != {}",
            actual.len(),
            expected.len()
        );
        return false;
    }
    let mut structural_mismatches = 0_usize;
    let mut float_violations = 0_usize;
    let mut maximum_difference = 0.0_f64;
    for (feature, reference) in actual.iter().zip(expected) {
        if feature.x != reference.x
            || feature.y != reference.y
            || feature.descriptor.to_hex() != reference.descriptor
            || feature.descriptor.count_ones() != reference.descriptor_ones
            || feature.spectral.len() != reference.spectral.len()
        {
            structural_mismatches += 1;
        }
        let scalar_differences = [
            axial_angle_difference(feature.angle, reference.angle),
            (feature.response - reference.response).abs(),
            (feature.coherence - reference.coherence).abs(),
            (feature.descriptor.balance() - reference.descriptor_balance).abs(),
            (feature.patch_stddev - reference.patch_stddev).abs(),
        ];
        for difference in scalar_differences.into_iter().chain(
            feature
                .spectral
                .iter()
                .zip(&reference.spectral)
                .map(|(left, right)| (left - right).abs()),
        ) {
            maximum_difference = maximum_difference.max(difference);
            if difference > FLOAT_TOLERANCE {
                float_violations += 1;
            }
        }
    }
    if structural_mismatches == 0 && float_violations == 0 {
        println!(
            "{stage:<28}  compatible     {} features; max={maximum_difference:.3e}",
            actual.len()
        );
        true
    } else {
        println!(
            "{stage:<28}  FAILED         structural={structural_mismatches}; float violations={float_violations}; max={maximum_difference:.3e}"
        );
        false
    }
}
