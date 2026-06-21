#![allow(clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use finger_bio_core::{
    DescriptorMode, EdgeMeasurementConfig, FeatureConfig, FeatureMatch, GrayImage, ImageDimensions,
    PatchEvidence, extract_features, match_features, measure_mosaic_edge, ransac_similarity,
    transform_residuals,
};

const TOLERANCE: f64 = 1.0e-10;

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    if !(3..=5).contains(&arguments.len()) {
        return Err("usage: matching-diff <first> <second> <output-dir> [width] [height]".into());
    }
    let first_path = PathBuf::from(&arguments[0]);
    let second_path = PathBuf::from(&arguments[1]);
    let output_dir = PathBuf::from(&arguments[2]);
    let width = parse_dimension(arguments.get(3), 64)?;
    let height = parse_dimension(arguments.get(4), 80)?;
    fs::create_dir_all(&output_dir)?;
    export_reference(&first_path, &second_path, &output_dir, width, height)?;

    let dimensions = ImageDimensions { width, height };
    let first_image = GrayImage::load(&first_path, dimensions)?;
    let second_image = GrayImage::load(&second_path, dimensions)?;
    let feature_config = FeatureConfig {
        max_features: 64,
        descriptor_mode: DescriptorMode::Random,
        ..FeatureConfig::default()
    };
    let first = extract_features(&first_image, feature_config)?;
    let second = extract_features(&second_image, feature_config)?;
    let measurement_config = EdgeMeasurementConfig::default();
    let matches = match_features(
        &first.features,
        &second.features,
        measurement_config.matching,
    );
    let ransac = ransac_similarity(&first.features, &second.features, &matches, 8.0);
    let residuals = transform_residuals(
        &first.features,
        &second.features,
        &ransac.inliers,
        ransac.transform,
    );
    let edge = measure_mosaic_edge(
        PatchEvidence {
            index: 0,
            enhanced_image: &first.gabor,
            foreground: &first.foreground,
            features: &first.features,
        },
        PatchEvidence {
            index: 1,
            enhanced_image: &second.gabor,
            foreground: &second.foreground,
            features: &second.features,
        },
        measurement_config,
    );

    let reference_matches = read_rows(&output_dir.join("matches.tsv"), false)?;
    let reference_inliers = read_rows(&output_dir.join("inliers.tsv"), true)?;
    let reference = read_values(&output_dir.join("result.txt"))?;
    let mut passed = true;
    passed &= compare_matches("tentative matches", &matches, &reference_matches);
    passed &= compare_inliers(
        "RANSAC inliers",
        &ransac.inliers,
        &residuals,
        &reference_inliers,
    );
    for (name, actual) in [
        ("angle", ransac.transform.angle),
        ("tx", ransac.transform.tx),
        ("ty", ransac.transform.ty),
        ("neighbor_ratio", edge.neighbor_consistency),
        ("overlap_ratio", edge.overlap_ratio),
        ("overlap_ncc", edge.overlap_ncc),
        ("average_hamming", edge.average_hamming),
        ("geometry_score", edge.geometry_score),
    ] {
        passed &= compare_scalar(name, actual, reference_f64(&reference, name)?);
    }
    passed &= compare_usize("neighbor_hits", edge.neighbor_hits, &reference)?;
    passed &= compare_usize("neighbor_total", edge.neighbor_total, &reference)?;
    passed &= compare_usize("overlap_pixels", edge.overlap_pixels, &reference)?;
    println!("Python reference artifacts: {}", output_dir.display());
    if !passed {
        return Err("matching differential comparison failed".into());
    }
    println!("Pairwise matching and geometric diagnostics are compatible.");
    Ok(())
}

fn parse_dimension(
    value: Option<&std::ffi::OsString>,
    default: usize,
) -> Result<usize, Box<dyn Error>> {
    Ok(value.map_or(Ok(default), |value| value.to_string_lossy().parse())?)
}

fn export_reference(
    first: &Path,
    second: &Path,
    output: &Path,
    width: usize,
    height: usize,
) -> Result<(), Box<dyn Error>> {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/export_matching_reference.py");
    let status = Command::new("python3")
        .args([
            script.as_os_str(),
            first.as_os_str(),
            second.as_os_str(),
            output.as_os_str(),
        ])
        .arg("--width")
        .arg(width.to_string())
        .arg("--height")
        .arg(height.to_string())
        .status()?;
    if !status.success() {
        return Err(format!("Python exporter exited with {status}").into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ReferenceRow {
    a: usize,
    b: usize,
    distance: f64,
    residual: Option<f64>,
}

fn read_rows(path: &Path, residual: bool) -> Result<Vec<ReferenceRow>, Box<dyn Error>> {
    fs::read_to_string(path)?
        .lines()
        .enumerate()
        .map(|(line_index, line)| {
            let columns: Vec<_> = line.split('\t').collect();
            let expected = if residual { 4 } else { 3 };
            if columns.len() != expected {
                return Err(format!(
                    "{}:{}: expected {expected} columns",
                    path.display(),
                    line_index + 1
                )
                .into());
            }
            Ok(ReferenceRow {
                a: columns[0].parse()?,
                b: columns[1].parse()?,
                distance: columns[2].parse()?,
                residual: residual.then(|| columns[3].parse()).transpose()?,
            })
        })
        .collect()
}

fn read_values(path: &Path) -> Result<HashMap<String, String>, Box<dyn Error>> {
    fs::read_to_string(path)?
        .lines()
        .map(|line| {
            line.split_once('=')
                .ok_or_else(|| format!("invalid result line: {line}").into())
                .map(|(key, value)| (key.to_owned(), value.to_owned()))
        })
        .collect()
}

fn reference_f64(values: &HashMap<String, String>, name: &str) -> Result<f64, Box<dyn Error>> {
    Ok(values
        .get(name)
        .ok_or_else(|| format!("missing {name}"))?
        .parse()?)
}

fn compare_matches(name: &str, actual: &[FeatureMatch], expected: &[ReferenceRow]) -> bool {
    let exact = actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(left, right)| {
            left.a == right.a
                && left.b == right.b
                && (left.distance - right.distance).abs() <= TOLERANCE
        });
    println!(
        "{name:<20} {} ({}/{})",
        if exact { "compatible" } else { "FAILED" },
        actual.len(),
        expected.len()
    );
    exact
}

fn compare_inliers(
    name: &str,
    actual: &[FeatureMatch],
    residuals: &[f64],
    expected: &[ReferenceRow],
) -> bool {
    let exact = actual.len() == expected.len()
        && actual
            .iter()
            .zip(residuals)
            .zip(expected)
            .all(|((left, residual), right)| {
                left.a == right.a
                    && left.b == right.b
                    && (left.distance - right.distance).abs() <= TOLERANCE
                    && (*residual - right.residual.unwrap()).abs() <= TOLERANCE
            });
    println!(
        "{name:<20} {} ({}/{})",
        if exact { "compatible" } else { "FAILED" },
        actual.len(),
        expected.len()
    );
    exact
}

fn compare_scalar(name: &str, actual: f64, expected: f64) -> bool {
    let difference = (actual - expected).abs();
    println!(
        "{name:<20} {} max={difference:.3e}",
        if difference <= TOLERANCE {
            "compatible"
        } else {
            "FAILED"
        }
    );
    difference <= TOLERANCE
}

fn compare_usize(
    name: &str,
    actual: usize,
    values: &HashMap<String, String>,
) -> Result<bool, Box<dyn Error>> {
    let expected: usize = values
        .get(name)
        .ok_or_else(|| format!("missing {name}"))?
        .parse()?;
    let exact = actual == expected;
    println!(
        "{name:<20} {} ({actual}/{expected})",
        if exact { "exact" } else { "FAILED" }
    );
    Ok(exact)
}
