use std::collections::HashMap;
use std::error::Error;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use finger_bio_core::preprocess::{
    gabor_bank_default, local_standardize_default, orientation_and_coherence_default,
    sobel_gradients,
};
use finger_bio_core::{GrayImage, ImageDimensions};

const FLOAT_TOLERANCE: f64 = 1.0e-10;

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

    export_python_reference(&input, &output_dir, width, height)?;
    let manifest = read_manifest(&output_dir.join("manifest.txt"))?;
    let dimensions = ImageDimensions {
        width: manifest_usize(&manifest, "width")?,
        height: manifest_usize(&manifest, "height")?,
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

    println!();
    println!("Python reference artifacts: {}", output_dir.display());
    if !passed {
        return Err("preprocessing differential comparison failed".into());
    }
    println!("All preprocessing stages are compatible.");
    Ok(())
}

fn parse_dimension(
    value: Option<&std::ffi::OsString>,
    default: usize,
    name: &str,
) -> Result<usize, Box<dyn Error>> {
    let Some(value) = value else {
        return Ok(default);
    };
    let parsed = value
        .to_str()
        .ok_or_else(|| format!("{name} is not valid UTF-8"))?
        .parse::<usize>()?;
    if parsed == 0 {
        return Err(format!("{name} must be greater than zero").into());
    }
    Ok(parsed)
}

fn export_python_reference(
    input: &Path,
    output_dir: &Path,
    width: usize,
    height: usize,
) -> Result<(), Box<dyn Error>> {
    let exporter =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/export_preprocess_reference.py");
    let status = Command::new("python3")
        .arg(exporter)
        .arg(input)
        .arg(output_dir)
        .arg("--width")
        .arg(width.to_string())
        .arg("--height")
        .arg(height.to_string())
        .status()?;
    if !status.success() {
        return Err(format!("Python reference exporter exited with {status}").into());
    }
    Ok(())
}

fn read_manifest(path: &Path) -> Result<HashMap<String, String>, Box<dyn Error>> {
    let mut values = HashMap::new();
    for (line_number, line) in fs::read_to_string(path)?.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(format!(
                "{}:{}: invalid manifest line",
                path.display(),
                line_number + 1
            )
            .into());
        };
        values.insert(key.to_owned(), value.to_owned());
    }
    Ok(values)
}

fn manifest_usize(manifest: &HashMap<String, String>, key: &str) -> Result<usize, Box<dyn Error>> {
    Ok(manifest
        .get(key)
        .ok_or_else(|| format!("manifest is missing {key}"))?
        .parse()?)
}

fn read_f64le(path: &Path) -> Result<Vec<f64>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let chunks = bytes.chunks_exact(8);
    if !chunks.remainder().is_empty() {
        return Err(format!("{} has a partial f64 value", path.display()).into());
    }
    Ok(chunks
        .map(|chunk| {
            let mut encoded = [0_u8; 8];
            encoded.copy_from_slice(chunk);
            f64::from_le_bytes(encoded)
        })
        .collect())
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
