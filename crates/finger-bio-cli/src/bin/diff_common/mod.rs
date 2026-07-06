#![allow(dead_code)]

use std::collections::HashMap;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub type DiffResult<T> = Result<T, Box<dyn Error>>;

pub fn parse_dimension(value: Option<&OsString>, default: usize, name: &str) -> DiffResult<usize> {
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

pub fn run_python_exporter(
    script_name: &str,
    paths: &[&Path],
    width: usize,
    height: usize,
) -> DiffResult<()> {
    let script = tools_script_path(script_name);
    let mut command = Command::new("python3");
    command.arg(script);
    for path in paths {
        command.arg(path);
    }
    let status = command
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

pub fn read_key_values(path: &Path) -> DiffResult<HashMap<String, String>> {
    let mut values = HashMap::new();
    for (line_number, line) in fs::read_to_string(path)?.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(format!(
                "{}:{}: invalid key/value line",
                path.display(),
                line_number + 1
            )
            .into());
        };
        values.insert(key.to_owned(), value.to_owned());
    }
    Ok(values)
}

pub fn key_value_usize(values: &HashMap<String, String>, key: &str) -> DiffResult<usize> {
    Ok(values
        .get(key)
        .ok_or_else(|| format!("missing {key}"))?
        .parse()?)
}

pub fn key_value_f64(values: &HashMap<String, String>, key: &str) -> DiffResult<f64> {
    Ok(values
        .get(key)
        .ok_or_else(|| format!("missing {key}"))?
        .parse()?)
}

pub fn read_f64le(path: &Path) -> DiffResult<Vec<f64>> {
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

fn tools_script_path(script_name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools")
        .join(script_name)
}
