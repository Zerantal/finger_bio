use std::fs;
use std::path::{Path, PathBuf};

use finger_bio_core::{
    FT9201_IMAGE_DIMENSIONS, Feature, FeatureConfig, GrayImage, RidgeMap,
    RidgeMapTopologyDiagnostic, RidgeTopologyEndpoint, RidgeTopologyEvent, SoftTopologyEvent,
    TopologyJunctionRejection, extract_features, ridgemap_derived_endpoints,
    ridgemap_derived_soft_topology, ridgemap_derived_topology, ridgemap_topology_diagnostics,
};

use super::visuals::{
    write_descriptor_flow_markdown, write_descriptor_index_markdown,
    write_frame_feature_visualizations,
};
use super::{AppResult, frame_name};

#[derive(Clone)]
pub(crate) struct FrameInput {
    pub(crate) path: PathBuf,
    pub(crate) raw: GrayImage,
    pub(crate) normalized: GrayImage,
    pub(crate) gabor: GrayImage,
    pub(crate) topology_gabor: GrayImage,
    pub(crate) foreground: GrayImage,
    pub(crate) features: Vec<Feature>,
    pub(crate) topology_binary: GrayImage,
    pub(crate) topology_binary_cleaned: GrayImage,
    pub(crate) topology_uncertainty: GrayImage,
    pub(crate) topology_raw_skeleton_high_res: GrayImage,
    pub(crate) topology_skeleton: GrayImage,
    pub(crate) topology_effective_adjacency_edges_high_res: Vec<(usize, usize)>,
    pub(crate) topology_ridge_map: RidgeMap,
    pub(crate) topology_junction_candidates: Vec<RidgeTopologyEvent>,
    pub(crate) topology_junction_rejections: Vec<TopologyJunctionRejection>,
    pub(crate) topology_trace_mask: GrayImage,
    pub(crate) topology_trace_junction_candidates: Vec<RidgeTopologyEvent>,
    pub(crate) topology_endpoints: Vec<RidgeTopologyEndpoint>,
    pub(crate) ridgemap_topology: Vec<RidgeTopologyEvent>,
    pub(crate) ridgemap_endpoints: Vec<RidgeTopologyEndpoint>,
    pub(crate) ridgemap_topology_diagnostics: Vec<RidgeMapTopologyDiagnostic>,
    pub(crate) ridgemap_soft_topology: Vec<SoftTopologyEvent>,
    pub(crate) topology_soft: Vec<SoftTopologyEvent>,
    pub(crate) topology: Vec<RidgeTopologyEvent>,
    pub(crate) topology_orientation: Vec<f64>,
    pub(crate) topology_coherence: Vec<f64>,
    pub(crate) foreground_coverage: f64,
}

pub(super) fn discover_frame_paths(inputs: &[PathBuf]) -> AppResult<Vec<PathBuf>> {
    if inputs.len() == 1 && inputs[0].is_dir() {
        return discover_frames_in_dir(&inputs[0]);
    }
    let mut paths = Vec::new();
    for input in inputs {
        if input.is_dir() {
            paths.extend(discover_frames_in_dir(input)?);
        } else {
            paths.push(input.clone());
        }
    }
    paths.sort_unstable();
    if paths.is_empty() {
        return Err("no raw or PGM frames found".into());
    }
    Ok(paths)
}

pub(super) fn discover_frames_in_dir(directory: &Path) -> AppResult<Vec<PathBuf>> {
    for pattern in [
        "sample-*.raw",
        "frame-*.raw",
        "*.raw",
        "sample-*.pgm",
        "frame-*.pgm",
        "*.pgm",
    ] {
        let mut matches = glob_in_dir(directory, pattern)?;
        if !matches.is_empty() {
            matches.sort_unstable();
            return Ok(matches);
        }
    }
    Err(format!("no raw or PGM frames found in {}", directory.display()).into())
}

fn glob_in_dir(directory: &Path, pattern: &str) -> AppResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let (prefix, suffix) = pattern
        .split_once('*')
        .ok_or_else(|| format!("unsupported glob pattern: {pattern}"))?;
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if name.starts_with(prefix) && name.ends_with(suffix) {
            paths.push(path);
        }
    }
    Ok(paths)
}

pub(super) fn load_frames(
    paths: &[PathBuf],
    feature_config: FeatureConfig,
) -> AppResult<Vec<FrameInput>> {
    paths
        .iter()
        .map(|path| {
            let raw = GrayImage::load(path, FT9201_IMAGE_DIMENSIONS)?;
            let extraction = extract_features(&raw, feature_config)?;
            let ridgemap_topology =
                ridgemap_derived_topology(&extraction.topology_ridge_map, raw.dimensions());
            let ridgemap_endpoints =
                ridgemap_derived_endpoints(&extraction.topology_ridge_map, raw.dimensions());
            let ridgemap_topology_diagnostics =
                ridgemap_topology_diagnostics(&extraction.topology_ridge_map, raw.dimensions());
            let ridgemap_soft_topology =
                ridgemap_derived_soft_topology(&extraction.topology_ridge_map, &ridgemap_endpoints);
            Ok(FrameInput {
                path: path.clone(),
                raw,
                normalized: extraction.normalized,
                gabor: extraction.gabor_masked,
                topology_gabor: extraction.gabor,
                foreground: extraction.foreground,
                features: extraction.features,
                topology_binary: extraction.topology_binary,
                topology_binary_cleaned: extraction.topology_binary_cleaned,
                topology_uncertainty: extraction.topology_uncertainty,
                topology_raw_skeleton_high_res: extraction.topology_raw_skeleton_high_res,
                topology_skeleton: extraction.topology_skeleton,
                topology_effective_adjacency_edges_high_res: extraction
                    .topology_effective_adjacency_edges_high_res,
                topology_ridge_map: extraction.topology_ridge_map,
                topology_junction_candidates: extraction.topology_junction_candidates,
                topology_junction_rejections: extraction.topology_junction_rejections,
                topology_trace_mask: extraction.topology_trace_mask,
                topology_trace_junction_candidates: extraction.topology_trace_junction_candidates,
                topology_endpoints: extraction.topology_endpoints,
                ridgemap_topology,
                ridgemap_endpoints,
                ridgemap_topology_diagnostics,
                ridgemap_soft_topology,
                topology_soft: extraction.topology_soft,
                topology: extraction.topology,
                topology_orientation: extraction.topology_orientation,
                topology_coherence: extraction.topology_coherence,
                foreground_coverage: extraction.foreground_coverage,
            })
        })
        .collect()
}

pub(super) fn write_frame_patch_assets(
    frames: &[FrameInput],
    patch_dir: &Path,
    preprocessed_dir: &Path,
    descriptor_dir: &Path,
    include_depth_band_visuals: bool,
    topology_feature_source: super::TopologyFeatureSource,
) -> AppResult<()> {
    let mut galleries = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        fs::write(patch_dir.join(format!("{name}.raw")), frame.raw.pixels())?;
        frame.raw.save_pgm(patch_dir.join(format!("{name}.pgm")))?;
        frame
            .normalized
            .save_pgm(preprocessed_dir.join(format!("{name}-normalized.pgm")))?;
        frame
            .gabor
            .save_pgm(preprocessed_dir.join(format!("{name}-gabor.pgm")))?;
        frame
            .foreground
            .save_pgm(preprocessed_dir.join(format!("{name}-foreground.pgm")))?;
        galleries.push(write_frame_feature_visualizations(
            frame,
            &name,
            descriptor_dir,
            include_depth_band_visuals,
            topology_feature_source,
        )?);
    }
    write_descriptor_index_markdown(descriptor_dir, &galleries)?;
    write_descriptor_flow_markdown(descriptor_dir, &galleries)?;
    Ok(())
}

pub(super) fn write_frame_patch_corpus(output_dir: &Path, frames: &[FrameInput]) -> AppResult<()> {
    let mut writer = csv::Writer::from_path(output_dir.join("patch-corpus.csv"))?;
    writer.write_record(["index", "patch", "source_image", "raw_path"])?;
    for (index, frame) in frames.iter().enumerate() {
        let name = frame_name(index);
        writer.write_record([
            index.to_string(),
            name.clone(),
            frame.path.display().to_string(),
            format!("patches/{name}.raw"),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::FRAME_PIXELS;
    use super::*;

    #[test]
    fn discover_frames_prefers_numbered_raw_frames() {
        let tempdir =
            std::env::temp_dir().join(format!("finger-bio-frames-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tempdir);
        fs::create_dir_all(&tempdir).unwrap();
        fs::write(tempdir.join("frame-002.raw"), vec![0; FRAME_PIXELS]).unwrap();
        fs::write(tempdir.join("frame-001.raw"), vec![0; FRAME_PIXELS]).unwrap();
        fs::write(tempdir.join("image.pgm"), b"P5\n64 80\n255\n").unwrap();

        let paths = discover_frames_in_dir(&tempdir).unwrap();

        assert_eq!(
            paths
                .iter()
                .map(|path| path.file_name().unwrap().to_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["frame-001.raw", "frame-002.raw"]
        );
        fs::remove_dir_all(tempdir).unwrap();
    }
}
