use std::collections::HashMap;

use super::*;

pub(super) fn discover_sources(inputs: &[PathBuf]) -> AppResult<Vec<SourceImage>> {
    let mut paths = Vec::new();
    for input in inputs {
        collect_images(input, &mut paths)?;
    }
    paths.sort();
    paths.dedup();
    Ok(paths
        .into_iter()
        .map(|path| {
            let dataset = path
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .unwrap_or("dataset");
            SourceImage {
                identity: identity_from_path(dataset, &path),
                path,
            }
        })
        .collect())
}

fn collect_images(path: &Path, output: &mut Vec<PathBuf>) -> AppResult<()> {
    if path.is_file() {
        if is_image(path) {
            output.push(path.to_path_buf());
        }
    } else if path.is_dir() {
        for entry in fs::read_dir(path)? {
            collect_images(&entry?.path(), output)?;
        }
    }
    Ok(())
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("tif" | "tiff" | "bmp" | "png" | "jpg" | "jpeg" | "pgm")
    )
}

pub(super) fn identity_from_path(dataset: &str, path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("unknown");
    let parts: Vec<_> = stem.split('_').collect();
    let finger = match parts.as_slice() {
        [finger, _] => (*finger).to_owned(),
        [subject, finger, ..] => format!("{subject}_{finger}"),
        _ => stem.to_owned(),
    };
    format!("{dataset}:{finger}")
}

pub(super) fn group_sources(sources: &[SourceImage]) -> HashMap<String, Vec<SourceImage>> {
    let mut grouped: HashMap<String, Vec<SourceImage>> = HashMap::new();
    for source in sources {
        grouped
            .entry(source.identity.clone())
            .or_default()
            .push(source.clone());
    }
    grouped
}

pub(super) fn choose_source(
    sources: &[SourceImage],
    identity: Option<&str>,
    seed: u64,
) -> AppResult<SourceImage> {
    let grouped = group_sources(sources);
    let selected_identity = if let Some(identity) = identity {
        identity.to_owned()
    } else {
        let mut identities: Vec<_> = grouped.keys().cloned().collect();
        identities.sort();
        identities.shuffle(&mut StdRng::seed_from_u64(seed));
        identities
            .into_iter()
            .next()
            .ok_or("no fingerprint images found")?
    };
    grouped
        .get(&selected_identity)
        .and_then(|images| images.first())
        .cloned()
        .ok_or_else(|| format!("identity not found: {selected_identity}").into())
}

pub(super) fn load_source(path: &Path) -> AppResult<GrayImage> {
    if path
        .extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("pgm"))
    {
        return Ok(GrayImage::from_pgm(&fs::read(path)?)?);
    }
    let decoded = image::open(path)?.to_luma8();
    let dimensions = ImageDimensions {
        width: decoded.width() as usize,
        height: decoded.height() as usize,
    };
    Ok(GrayImage::new(dimensions, decoded.into_raw())?)
}
