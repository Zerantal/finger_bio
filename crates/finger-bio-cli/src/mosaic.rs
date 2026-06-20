#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::struct_excessive_bools,
    clippy::too_many_lines
)]

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, ValueEnum};
use finger_bio_core::{
    DescriptorMode, EdgeAcceptanceConfig, EdgeMeasurementConfig, Feature, FeatureConfig, GrayImage,
    ImageDimensions, MatchConfig, MosaicEdge, PatchEvidence, SimilarityTransform,
    apply_edge_acceptance, connected_components, extract_features, measure_mosaic_edge,
    transform_angle_error_degrees, transform_translation_error,
};
use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

type AppError = Box<dyn Error + Send + Sync>;
type AppResult<T> = Result<T, AppError>;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum SampleMode {
    Clustered,
    #[default]
    Random,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum DescriptorChoice {
    #[default]
    Random,
    Context,
    Hybrid,
    Profile,
}

impl From<DescriptorChoice> for DescriptorMode {
    fn from(value: DescriptorChoice) -> Self {
        match value {
            DescriptorChoice::Random => Self::Random,
            DescriptorChoice::Context => Self::Context,
            DescriptorChoice::Hybrid => Self::Hybrid,
            DescriptorChoice::Profile => Self::Profile,
        }
    }
}

#[derive(Clone, Debug, Args)]
pub struct MosaicOptions {
    /// Fingerprint dataset directories or image files.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long, default_value_t = 30)]
    patches: usize,
    #[arg(long, value_enum, default_value_t = SampleMode::Random)]
    sample_mode: SampleMode,
    #[arg(long, default_value_t = 24.0)]
    center_jitter: f64,
    #[arg(long, default_value_t = 25.0)]
    rotation_jitter: f64,
    #[arg(long, default_value_t = -180.0, allow_hyphen_values = true)]
    rotation_min: f64,
    #[arg(long, default_value_t = 180.0, allow_hyphen_values = true)]
    rotation_max: f64,
    #[arg(long, default_value_t = 1.0)]
    contrast: f64,
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    brightness: f64,
    #[arg(long, default_value_t = 0.0)]
    noise: f64,
    #[arg(long, default_value_t = 64)]
    patch_width: usize,
    #[arg(long, default_value_t = 80)]
    patch_height: usize,
    #[arg(long, default_value_t = 64)]
    max_features: usize,
    #[arg(long, value_enum, default_value_t = DescriptorChoice::Random)]
    descriptor_mode: DescriptorChoice,
    #[arg(long, default_value_t = 75.0)]
    min_response_pct: f64,
    #[arg(long, default_value_t = 0.18)]
    min_coherence: f64,
    #[arg(long, default_value_t = 10)]
    border: usize,
    #[arg(long, default_value_t = 84)]
    max_distance: usize,
    #[arg(long, default_value_t = 0.85)]
    ratio: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    mutual: bool,
    #[arg(long, default_value_t = 8.0)]
    ransac_error: f64,
    #[arg(long, default_value_t = 20.0)]
    spectral_weight: f64,
    #[arg(long, default_value_t = 0.8)]
    spectral_max_distance: f64,
    #[arg(long, default_value_t = 2)]
    edge_min_inliers: usize,
    #[arg(long, default_value_t = 3)]
    edge_base_min_inliers: usize,
    #[arg(long, default_value_t = 40.0)]
    edge_max_hamming: f64,
    #[arg(long, default_value_t = 4.5)]
    edge_max_residual: f64,
    #[arg(long, default_value_t = 8.0)]
    edge_min_spread: f64,
    #[arg(long, default_value_t = 40.0)]
    edge_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    edge_min_neighbor: f64,
    #[arg(long, default_value_t = 0.65)]
    edge_min_corr: f64,
    #[arg(long, default_value_t = 0.75)]
    edge_base_min_corr: f64,
    #[arg(long)]
    edge_cycle_confirm: bool,
    #[arg(long, default_value_t = 2)]
    edge_cycle_min_inliers: usize,
    #[arg(long, default_value_t = 0.0)]
    edge_cycle_min_geometry: f64,
    #[arg(long, default_value_t = 0.0)]
    edge_cycle_min_neighbor: f64,
    #[arg(long, default_value_t = 8.0)]
    edge_cycle_angle_error: f64,
    #[arg(long, default_value_t = 12.0)]
    edge_cycle_translation_error: f64,
    #[arg(long)]
    no_promote_provisional: bool,
    #[arg(long, default_value_t = 2)]
    promote_min_inliers: usize,
    #[arg(long, default_value_t = 0.65)]
    promote_min_corr: f64,
    #[arg(long, default_value_t = 8.0)]
    promote_min_spread: f64,
    #[arg(long, default_value_t = 40.0)]
    promote_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    promote_min_neighbor: f64,
    #[arg(long, default_value_t = 6.0)]
    promote_angle_error: f64,
    #[arg(long, default_value_t = 8.0)]
    promote_translation_error: f64,
    #[arg(long)]
    expand_components: bool,
    #[arg(long)]
    no_expand_components: bool,
    #[arg(long, default_value_t = 2)]
    expand_min_support: usize,
    #[arg(long, default_value_t = 2)]
    expand_min_inliers: usize,
    #[arg(long, default_value_t = 3)]
    expand_strong_inliers: usize,
    #[arg(long, default_value_t = 1)]
    expand_min_strong_support: usize,
    #[arg(long, default_value_t = 8.0)]
    expand_min_spread: f64,
    #[arg(long, default_value_t = 64.0)]
    expand_max_hamming: f64,
    #[arg(long, default_value_t = 9_999.0)]
    expand_max_spectral: f64,
    #[arg(long, default_value_t = 40.0)]
    expand_min_geometry: f64,
    #[arg(long, default_value_t = 0.25)]
    expand_min_neighbor: f64,
    #[arg(long, default_value_t = 0.65)]
    expand_min_corr: f64,
    #[arg(long, default_value_t = 4.5)]
    expand_max_residual: f64,
    #[arg(long, default_value_t = 8.0)]
    expand_angle_error: f64,
    #[arg(long, default_value_t = 12.0)]
    expand_translation_error: f64,
    #[arg(long, default_value_t = 20.0)]
    expand_spectral_weight: f64,
    #[arg(long, default_value_t = 2)]
    ncc_step: usize,
    #[arg(long, default_value_t = 20)]
    ncc_min_pixels: usize,
    #[arg(long, default_value_t = 50.0)]
    ncc_weight: f64,
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    /// Accepted for compatibility; Rayon schedules work dynamically.
    #[arg(long, default_value_t = 8)]
    chunksize: usize,
    #[arg(long, default_value_t = 5.0)]
    audit_max_angle: f64,
    #[arg(long, default_value_t = 8.0)]
    audit_max_translation: f64,
    #[arg(long)]
    no_place_components: bool,
    /// Compatibility flag; descriptor visual sheets are not emitted by Rust yet.
    #[arg(long)]
    no_descriptor_visuals: bool,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicSimArgs {
    #[command(flatten)]
    options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-sim")]
    output_dir: PathBuf,
    #[arg(long)]
    identity: Option<String>,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Clone, Debug, Args)]
pub struct MosaicBatchArgs {
    #[command(flatten)]
    options: MosaicOptions,
    #[arg(long, default_value = "captures/mosaic-batch")]
    output_dir: PathBuf,
    #[arg(long)]
    identity: Vec<String>,
    #[arg(long, default_value_t = 10)]
    identities: usize,
    #[arg(long, default_value_t = 1)]
    batch_seed: u64,
    #[arg(long, default_value = "1,2,3")]
    seeds: String,
}

#[derive(Clone, Debug)]
struct SourceImage {
    path: PathBuf,
    identity: String,
}

#[derive(Clone)]
struct RawPatch {
    index: usize,
    name: String,
    identity: String,
    source_path: PathBuf,
    center_x: f64,
    center_y: f64,
    rotation_degrees: f64,
    image: GrayImage,
}

struct MosaicPatch {
    raw: RawPatch,
    enhanced: GrayImage,
    features: Vec<Feature>,
}

struct SimulationResult {
    patches: Vec<MosaicPatch>,
    edges: Vec<MosaicEdge>,
    poses: Vec<Option<SimilarityTransform>>,
    ground_truth: Vec<SimilarityTransform>,
    runtime_seconds: f64,
}

pub fn run_sim_command(arguments: &MosaicSimArgs) -> AppResult<()> {
    validate_options(&arguments.options)?;
    let result = run_simulation(
        &arguments.options,
        arguments.identity.as_deref(),
        arguments.seed,
        &arguments.output_dir,
        false,
    )?;
    println!(
        "mosaic simulation complete: {}",
        arguments.output_dir.display()
    );
    println!("patches: {}", result.patches.len());
    println!(
        "accepted edges: {}/{}",
        result.edges.iter().filter(|edge| edge.accepted).count(),
        result.edges.len()
    );
    println!(
        "components: {}",
        connected_components(result.patches.len(), &result.edges).len()
    );
    println!(
        "estimated patches: {}/{}",
        result.poses.iter().flatten().count(),
        result.patches.len()
    );
    println!("jobs: {}", arguments.options.jobs);
    println!("runtime_s: {:.2}", result.runtime_seconds);
    Ok(())
}

pub fn run_batch_command(arguments: &MosaicBatchArgs) -> AppResult<()> {
    validate_options(&arguments.options)?;
    let seeds = parse_seeds(&arguments.seeds)?;
    let sources = discover_sources(&arguments.options.inputs)?;
    let mut identities = if arguments.identity.is_empty() {
        let mut values: Vec<_> = group_sources(&sources).into_keys().collect();
        values.sort();
        values.shuffle(&mut StdRng::seed_from_u64(arguments.batch_seed));
        values.truncate(arguments.identities);
        values
    } else {
        arguments.identity.clone()
    };
    identities.dedup();
    if identities.is_empty() || seeds.is_empty() {
        return Err("batch requires at least one identity and seed".into());
    }
    fs::create_dir_all(&arguments.output_dir)?;
    let mut rows = Vec::new();
    let total = identities.len() * seeds.len();
    for (run_index, (identity, seed)) in identities
        .iter()
        .flat_map(|identity| seeds.iter().map(move |seed| (identity, seed)))
        .enumerate()
    {
        let run_id = format!("{}__seed-{seed}", safe_name(identity));
        let output = arguments.output_dir.join(&run_id);
        println!(
            "[{}/{}] mosaic-batch {} seed={seed}",
            run_index + 1,
            total,
            identity
        );
        let result = run_simulation(&arguments.options, Some(identity), *seed, &output, true)?;
        let row = summary_row(
            &run_id,
            identity,
            *seed,
            &output,
            &result,
            &arguments.options,
        );
        println!(
            "  accepted {}/{} bad={} estimated={}/{} largest={} runtime_s={:.2}",
            row.accepted_edges,
            row.pairwise_edges,
            row.bad_accepted_edges,
            row.estimated_patches,
            row.patches,
            row.largest_component,
            row.runtime_seconds
        );
        rows.push(row);
    }
    write_batch_outputs(
        &arguments.output_dir,
        &identities,
        &seeds,
        &rows,
        &arguments.options,
    )?;
    println!("mosaic batch complete: {}", arguments.output_dir.display());
    println!("runs: {}", rows.len());
    println!(
        "bad accepted edges total: {}",
        rows.iter().map(|row| row.bad_accepted_edges).sum::<usize>()
    );
    println!(
        "wrote {}",
        arguments
            .output_dir
            .join("mosaic-batch-summary.csv")
            .display()
    );
    Ok(())
}

fn validate_options(options: &MosaicOptions) -> AppResult<()> {
    if options.patches < 2 || options.patch_width == 0 || options.patch_height == 0 {
        return Err("patch count must be at least 2 and dimensions must be positive".into());
    }
    if options.jobs == 0 || options.chunksize == 0 {
        return Err("jobs and chunksize must be positive".into());
    }
    if matches!(options.sample_mode, SampleMode::Random)
        && options.rotation_max <= options.rotation_min
    {
        return Err("rotation-max must be greater than rotation-min".into());
    }
    Ok(())
}

fn run_simulation(
    options: &MosaicOptions,
    identity: Option<&str>,
    seed: u64,
    output_dir: &Path,
    batch_defaults: bool,
) -> AppResult<SimulationResult> {
    let started = Instant::now();
    fs::create_dir_all(output_dir)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.jobs)
        .build()?;
    let sources = discover_sources(&options.inputs)?;
    let source = choose_source(&sources, identity, seed)?;
    let source_image = load_source(&source.path)?;
    let raw = sample_patches(options, &source, &source_image, seed)?;
    let feature_config = feature_config(options);
    let patches: Vec<_> = pool.install(|| {
        raw.into_par_iter()
            .map(|raw| {
                let extraction = extract_features(&raw.image, feature_config)?;
                Ok(MosaicPatch {
                    raw,
                    enhanced: extraction.gabor,
                    features: extraction.features,
                })
            })
            .collect::<Result<Vec<_>, finger_bio_core::FeatureError>>()
    })?;

    let measurement = measurement_config(options);
    let pairs: Vec<_> = (0..patches.len())
        .flat_map(|first| (first + 1..patches.len()).map(move |second| (first, second)))
        .collect();
    let mut edges: Vec<_> = pool.install(|| {
        pairs
            .par_iter()
            .map(|(first, second)| {
                measure_mosaic_edge(
                    PatchEvidence {
                        index: *first,
                        enhanced_image: &patches[*first].enhanced,
                        features: &patches[*first].features,
                    },
                    PatchEvidence {
                        index: *second,
                        enhanced_image: &patches[*second].enhanced,
                        features: &patches[*second].features,
                    },
                    measurement,
                )
            })
            .collect()
    });
    apply_edge_acceptance(
        patches.len(),
        &mut edges,
        acceptance_config(options, batch_defaults),
    );
    let ground_truth: Vec<_> = patches
        .iter()
        .map(|patch| patch_to_source_transform(&patch.raw, options))
        .collect();
    let poses = build_poses(
        patches.len(),
        &edges,
        &ground_truth,
        !options.no_place_components,
    );
    let result = SimulationResult {
        patches,
        edges,
        poses,
        ground_truth,
        runtime_seconds: started.elapsed().as_secs_f64(),
    };
    write_run_outputs(output_dir, &result, options)?;
    Ok(result)
}

fn feature_config(options: &MosaicOptions) -> FeatureConfig {
    FeatureConfig {
        max_features: options.max_features,
        min_response_percentile: options.min_response_pct,
        min_coherence: options.min_coherence,
        border: options.border,
        nonmax_radius: 4,
        descriptor_mode: options.descriptor_mode.into(),
    }
}

fn measurement_config(options: &MosaicOptions) -> EdgeMeasurementConfig {
    EdgeMeasurementConfig {
        matching: MatchConfig {
            max_distance: options.max_distance,
            ratio: options.ratio,
            mutual: options.mutual,
            spectral_weight: options.spectral_weight,
            spectral_max_distance: options.spectral_max_distance,
        },
        ransac_error: options.ransac_error,
        min_inliers: options.edge_min_inliers,
        max_hamming: options.edge_max_hamming,
        max_residual: options.edge_max_residual,
        min_spread: options.edge_min_spread,
        min_geometry: options.edge_min_geometry,
        min_neighbor: options.edge_min_neighbor,
        min_correlation: options.edge_min_corr,
        expansion_min_inliers: options.expand_min_inliers,
        expansion_max_hamming: options.expand_max_hamming,
        expansion_max_spectral: options.expand_max_spectral,
        expansion_max_residual: options.expand_max_residual,
        expansion_min_spread: options.expand_min_spread,
        expansion_min_geometry: options.expand_min_geometry,
        expansion_min_neighbor: options.expand_min_neighbor,
        ncc_step: options.ncc_step,
        ncc_min_pixels: options.ncc_min_pixels,
        ncc_weight: options.ncc_weight,
    }
}

fn acceptance_config(options: &MosaicOptions, batch_defaults: bool) -> EdgeAcceptanceConfig {
    EdgeAcceptanceConfig {
        base_min_inliers: options.edge_base_min_inliers,
        base_min_correlation: options.edge_base_min_corr,
        min_geometry: options.edge_min_geometry,
        min_neighbor: options.edge_min_neighbor,
        cycle_confirm: options.edge_cycle_confirm,
        cycle_min_inliers: options.edge_cycle_min_inliers,
        cycle_min_geometry: options.edge_cycle_min_geometry,
        cycle_min_neighbor: options.edge_cycle_min_neighbor,
        cycle_angle_error_degrees: options.edge_cycle_angle_error,
        cycle_translation_error: options.edge_cycle_translation_error,
        promote_provisional: !options.no_promote_provisional,
        promote_min_inliers: options.promote_min_inliers,
        promote_min_correlation: options.promote_min_corr,
        promote_min_spread: options.promote_min_spread,
        promote_min_geometry: options.promote_min_geometry,
        promote_min_neighbor: options.promote_min_neighbor,
        promote_angle_error_degrees: options.promote_angle_error,
        promote_translation_error: options.promote_translation_error,
        expand_components: !options.no_expand_components
            && (options.expand_components || batch_defaults),
        expand_min_support: options.expand_min_support,
        expand_min_inliers: options.expand_min_inliers,
        expand_strong_inliers: options.expand_strong_inliers,
        expand_min_strong_support: options.expand_min_strong_support,
        expand_min_spread: options.expand_min_spread,
        expand_max_hamming: options.expand_max_hamming,
        expand_max_spectral: options.expand_max_spectral,
        expand_min_geometry: options.expand_min_geometry,
        expand_min_neighbor: options.expand_min_neighbor,
        expand_min_correlation: options.expand_min_corr,
        expand_max_residual: options.expand_max_residual,
        expand_angle_error_degrees: options.expand_angle_error,
        expand_translation_error: options.expand_translation_error,
        expand_spectral_weight: options.expand_spectral_weight,
        ncc_min_pixels: options.ncc_min_pixels,
    }
}

fn discover_sources(inputs: &[PathBuf]) -> AppResult<Vec<SourceImage>> {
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

fn identity_from_path(dataset: &str, path: &Path) -> String {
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

fn group_sources(sources: &[SourceImage]) -> HashMap<String, Vec<SourceImage>> {
    let mut grouped: HashMap<String, Vec<SourceImage>> = HashMap::new();
    for source in sources {
        grouped
            .entry(source.identity.clone())
            .or_default()
            .push(source.clone());
    }
    grouped
}

fn choose_source(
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

fn load_source(path: &Path) -> AppResult<GrayImage> {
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

fn sample_patches(
    options: &MosaicOptions,
    source: &SourceImage,
    image: &GrayImage,
    seed: u64,
) -> AppResult<Vec<RawPatch>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let diagonal = (options.patch_width as f64).hypot(options.patch_height as f64);
    let margin = (diagonal / 2.0
        + if matches!(options.sample_mode, SampleMode::Clustered) {
            options.center_jitter
        } else {
            0.0
        }
        + 4.0)
        .ceil();
    if image.width() as f64 <= margin * 2.0 || image.height() as f64 <= margin * 2.0 {
        return Err(format!(
            "source {} is too small for requested patches",
            source.path.display()
        )
        .into());
    }
    let base = valid_center(image, margin, &mut rng);
    let noise = (options.noise > 0.0)
        .then(|| Normal::new(0.0, options.noise))
        .transpose()?;
    let mut patches = Vec::with_capacity(options.patches);
    for index in 0..options.patches {
        let (center_x, center_y, rotation_degrees) = match options.sample_mode {
            SampleMode::Clustered => (
                base.0 + rng.gen_range(-options.center_jitter..options.center_jitter),
                base.1 + rng.gen_range(-options.center_jitter..options.center_jitter),
                rng.gen_range(-options.rotation_jitter..options.rotation_jitter),
            ),
            SampleMode::Random => {
                let center = valid_center(image, margin, &mut rng);
                (
                    center.0,
                    center.1,
                    rng.gen_range(options.rotation_min..options.rotation_max),
                )
            }
        };
        let sampled = sample_patch(
            image,
            options,
            center_x,
            center_y,
            rotation_degrees,
            noise.as_ref(),
            &mut rng,
        );
        patches.push(RawPatch {
            index,
            name: format!("patch-{:03}", index + 1),
            identity: source.identity.clone(),
            source_path: source.path.clone(),
            center_x,
            center_y,
            rotation_degrees,
            image: GrayImage::new(
                ImageDimensions {
                    width: options.patch_width,
                    height: options.patch_height,
                },
                sampled,
            )?,
        });
    }
    Ok(patches)
}

fn valid_center(image: &GrayImage, margin: f64, rng: &mut StdRng) -> (f64, f64) {
    (
        rng.gen_range(margin..image.width() as f64 - margin),
        rng.gen_range(margin..image.height() as f64 - margin),
    )
}

fn sample_patch(
    source: &GrayImage,
    options: &MosaicOptions,
    center_x: f64,
    center_y: f64,
    rotation_degrees: f64,
    noise: Option<&Normal<f64>>,
    rng: &mut StdRng,
) -> Vec<u8> {
    let angle = rotation_degrees.to_radians();
    let cosine = angle.cos();
    let sine = angle.sin();
    let half_width = (options.patch_width - 1) as f64 / 2.0;
    let half_height = (options.patch_height - 1) as f64 / 2.0;
    let mut pixels = Vec::with_capacity(options.patch_width * options.patch_height);
    for y in 0..options.patch_height {
        let local_y = y as f64 - half_height;
        for x in 0..options.patch_width {
            let local_x = x as f64 - half_width;
            let sample_x = center_x + local_x * cosine - local_y * sine;
            let sample_y = center_y + local_x * sine + local_y * cosine;
            let mut value = sample_bilinear(source, sample_x, sample_y);
            value = 128.0 + (value - 128.0) * options.contrast + options.brightness;
            if let Some(distribution) = noise {
                value += distribution.sample(rng);
            }
            pixels.push(clamp_u8(value));
        }
    }
    pixels
}

fn sample_bilinear(image: &GrayImage, x: f64, y: f64) -> f64 {
    if x < 0.0 || y < 0.0 || x > (image.width() - 1) as f64 || y > (image.height() - 1) as f64 {
        return 128.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width() - 1);
    let y1 = (y0 + 1).min(image.height() - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let top = f64::from(image.pixels()[y0 * image.width() + x0]) * (1.0 - fx)
        + f64::from(image.pixels()[y0 * image.width() + x1]) * fx;
    let bottom = f64::from(image.pixels()[y1 * image.width() + x0]) * (1.0 - fx)
        + f64::from(image.pixels()[y1 * image.width() + x1]) * fx;
    top * (1.0 - fy) + bottom * fy
}

fn clamp_u8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round_ties_even() as u8
}

fn patch_to_source_transform(patch: &RawPatch, options: &MosaicOptions) -> SimilarityTransform {
    let angle = patch.rotation_degrees.to_radians();
    let half_width = (options.patch_width - 1) as f64 / 2.0;
    let half_height = (options.patch_height - 1) as f64 / 2.0;
    let cosine = angle.cos();
    let sine = angle.sin();
    SimilarityTransform {
        angle,
        tx: patch.center_x - (half_width * cosine - half_height * sine),
        ty: patch.center_y - (half_width * sine + half_height * cosine),
    }
}

fn build_poses(
    node_count: usize,
    edges: &[MosaicEdge],
    ground_truth: &[SimilarityTransform],
    place_components: bool,
) -> Vec<Option<SimilarityTransform>> {
    let mut adjacency = vec![Vec::new(); node_count];
    let mut accepted: Vec<_> = edges.iter().filter(|edge| edge.accepted).collect();
    accepted.sort_by(|left, right| right.score.total_cmp(&left.score));
    for edge in accepted {
        adjacency[edge.a].push((edge.b, edge.transform_ab.inverse()));
        adjacency[edge.b].push((edge.a, edge.transform_ab));
    }
    let components = connected_components(node_count, edges);
    let selected: Vec<_> = if place_components {
        components
            .into_iter()
            .filter(|component| component.len() >= 2)
            .collect()
    } else {
        components.into_iter().take(1).collect()
    };
    let mut poses = vec![None; node_count];
    for component in selected {
        let anchor = *component
            .iter()
            .max_by_key(|node| adjacency[**node].len())
            .unwrap();
        poses[anchor] = Some(ground_truth[anchor]);
        let mut queue = VecDeque::from([anchor]);
        while let Some(current) = queue.pop_front() {
            for (neighbor, transform) in &adjacency[current] {
                if poses[*neighbor].is_none() {
                    poses[*neighbor] = Some(poses[current].unwrap().compose(*transform));
                    queue.push_back(*neighbor);
                }
            }
        }
    }
    poses
}

fn write_run_outputs(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> AppResult<()> {
    let patch_dir = output.join("patches");
    fs::create_dir_all(&patch_dir)?;
    for patch in &result.patches {
        fs::write(
            patch_dir.join(format!("{}.raw", patch.raw.name)),
            patch.raw.image.pixels(),
        )?;
        patch
            .raw
            .image
            .save_pgm(patch_dir.join(format!("{}.pgm", patch.raw.name)))?;
    }
    write_patch_corpus(output, result)?;
    let ground_truth: Vec<_> = result.ground_truth.iter().copied().map(Some).collect();
    render_mosaic(&result.patches, &ground_truth)?
        .save_pgm(output.join("mosaic-ground-truth.pgm"))?;
    render_mosaic(&result.patches, &result.poses)?.save_pgm(output.join("mosaic-estimated.pgm"))?;
    write_patches_csv(output, result)?;
    write_edges_csv(output, result)?;
    write_report(output, result, options)?;
    Ok(())
}

fn write_patch_corpus(output: &Path, result: &SimulationResult) -> AppResult<()> {
    let mut text =
        String::from("index,patch,identity,source_image,center_x,center_y,rotation_deg,raw_path\n");
    for patch in &result.patches {
        text.push_str(&format!(
            "{},{},{},{},{:.17},{:.17},{:.17},{}\n",
            patch.raw.index,
            patch.raw.name,
            csv_escape(&patch.raw.identity),
            csv_escape(&patch.raw.source_path.display().to_string()),
            patch.raw.center_x,
            patch.raw.center_y,
            patch.raw.rotation_degrees,
            csv_escape(&format!("patches/{}.raw", patch.raw.name)),
        ));
    }
    fs::write(output.join("patch-corpus.csv"), text)?;
    Ok(())
}

fn render_mosaic(
    patches: &[MosaicPatch],
    poses: &[Option<SimilarityTransform>],
) -> AppResult<GrayImage> {
    let mut corners = Vec::new();
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for (x, y) in [
            (0.0, 0.0),
            ((patch.raw.image.width() - 1) as f64, 0.0),
            (0.0, (patch.raw.image.height() - 1) as f64),
            (
                (patch.raw.image.width() - 1) as f64,
                (patch.raw.image.height() - 1) as f64,
            ),
        ] {
            corners.push(pose.transform_point(x, y));
        }
    }
    if corners.is_empty() {
        let dimensions = patches.first().map_or(
            ImageDimensions {
                width: 1,
                height: 1,
            },
            |patch| patch.raw.image.dimensions(),
        );
        return Ok(GrayImage::new(
            dimensions,
            vec![128; dimensions.pixel_count()],
        )?);
    }
    let min_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let min_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let max_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let max_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let width = (max_x - min_x + 1.0).max(1.0) as usize;
    let height = (max_y - min_y + 1.0).max(1.0) as usize;
    let mut sums = vec![0.0; width * height];
    let mut weights = vec![0.0; width * height];
    for (patch, pose) in patches.iter().zip(poses) {
        let Some(pose) = pose else { continue };
        for y in 0..patch.raw.image.height() {
            for x in 0..patch.raw.image.width() {
                let point = pose.transform_point(x as f64, y as f64);
                let local_x = point.0 - min_x;
                let local_y = point.1 - min_y;
                let base_x = local_x.floor() as isize;
                let base_y = local_y.floor() as isize;
                let fraction_x = local_x - base_x as f64;
                let fraction_y = local_y - base_y as f64;
                let value = f64::from(patch.raw.image.pixels()[y * patch.raw.image.width() + x]);
                for (dx, x_weight) in [(0, 1.0 - fraction_x), (1, fraction_x)] {
                    for (dy, y_weight) in [(0, 1.0 - fraction_y), (1, fraction_y)] {
                        let output_x = base_x + dx;
                        let output_y = base_y + dy;
                        if output_x >= 0
                            && output_y >= 0
                            && output_x < width as isize
                            && output_y < height as isize
                        {
                            let index = output_y as usize * width + output_x as usize;
                            let weight = x_weight * y_weight;
                            sums[index] += value * weight;
                            weights[index] += weight;
                        }
                    }
                }
            }
        }
    }
    let pixels = sums
        .iter()
        .zip(weights)
        .map(|(sum, weight)| {
            if weight == 0.0 {
                128
            } else {
                clamp_u8(sum / weight)
            }
        })
        .collect();
    Ok(GrayImage::new(ImageDimensions { width, height }, pixels)?)
}

fn component_map(node_count: usize, edges: &[MosaicEdge]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let components = connected_components(node_count, edges);
    let mut ids = vec![0; node_count];
    for (component_index, component) in components.iter().enumerate() {
        for node in component {
            ids[*node] = component_index + 1;
        }
    }
    (components, ids)
}

fn write_patches_csv(output: &Path, result: &SimulationResult) -> AppResult<()> {
    let (components, ids) = component_map(result.patches.len(), &result.edges);
    let mut text = String::from(
        "patch,component_id,component_size,identity,source_image,center_x,center_y,rotation_deg,features,estimated,angle_error_deg,translation_error\n",
    );
    for patch in &result.patches {
        let index = patch.raw.index;
        let pose = result.poses[index];
        let component_id = ids[index];
        text.push_str(&format!(
            "{},{},{},{},{},{:.2},{:.2},{:.2},{},{},{},{}\n",
            patch.raw.name,
            component_id,
            components[component_id - 1].len(),
            csv_escape(&patch.raw.identity),
            csv_escape(&patch.raw.source_path.display().to_string()),
            patch.raw.center_x,
            patch.raw.center_y,
            patch.raw.rotation_degrees,
            patch.features.len(),
            if pose.is_some() { "yes" } else { "no" },
            pose.map(|value| format!(
                "{:.2}",
                transform_angle_error_degrees(value, result.ground_truth[index])
            ))
            .unwrap_or_default(),
            pose.map(|value| format!(
                "{:.2}",
                transform_translation_error(value, result.ground_truth[index])
            ))
            .unwrap_or_default(),
        ));
    }
    fs::write(output.join("patches.csv"), text)?;
    Ok(())
}

fn write_edges_csv(output: &Path, result: &SimulationResult) -> AppResult<()> {
    let (_, ids) = component_map(result.patches.len(), &result.edges);
    let mut edges: Vec<_> = result.edges.iter().collect();
    edges.sort_by(|left, right| {
        right
            .accepted
            .cmp(&left.accepted)
            .then_with(|| right.score.total_cmp(&left.score))
    });
    let mut text = String::from(
        "a,b,component_id,accepted,base_accepted,provisional,cycle_confirmed,expanded,inliers,avg_hamming,avg_spectral,residual_rms,inlier_spread,overlap_ratio,overlap_ncc,overlap_corr,overlap_pixels,neighbor_consistency,neighbor_hits,neighbor_total,geometry_score,score,angle_deg,tx,ty,gt_angle_error_deg,gt_translation_error\n",
    );
    for edge in edges {
        let truth = result.ground_truth[edge.b]
            .inverse()
            .compose(result.ground_truth[edge.a]);
        let component = if edge.accepted && ids[edge.a] == ids[edge.b] {
            ids[edge.a]
        } else {
            0
        };
        text.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{:.2},{:.4},{:.2},{:.2},{:.3},{:.4},{:.4},{},{:.3},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}\n",
            result.patches[edge.a].raw.name,
            result.patches[edge.b].raw.name,
            component,
            yes_no(edge.accepted), yes_no(edge.base_accepted), yes_no(edge.provisional),
            yes_no(edge.cycle_confirmed), yes_no(edge.expanded), edge.inliers,
            edge.average_hamming, edge.average_spectral, edge.residual_rms, edge.inlier_spread,
            edge.overlap_ratio, edge.overlap_ncc, edge.overlap_correlation, edge.overlap_pixels,
            edge.neighbor_consistency, edge.neighbor_hits, edge.neighbor_total,
            edge.geometry_score, edge.score, edge.transform_ab.angle.to_degrees(),
            edge.transform_ab.tx, edge.transform_ab.ty,
            transform_angle_error_degrees(edge.transform_ab, truth),
            transform_translation_error(edge.transform_ab, truth),
        ));
    }
    fs::write(output.join("pairwise-matches.csv"), text)?;
    Ok(())
}

fn write_report(
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> AppResult<()> {
    let components = connected_components(result.patches.len(), &result.edges);
    let estimated = result.poses.iter().flatten().count();
    let report = format!(
        "FT9201 mosaic simulation\n========================\n\npatch_size: {}x{}\npatches: {}\nestimated_patches: {}\npairwise_edges: {}\nbase_edges: {}\naccepted_edges: {}\nprovisional_edges: {}\ncycle_confirmed_edges: {}\nexpanded_edges: {}\ncomponents: {}\nnontrivial_components: {}\nlargest_component: {}\ncomponent_sizes: {}\nsample_mode: {:?}\nmax_features: {}\njobs: {}\nruntime_s: {:.2}\n\noutputs:\n- patch-corpus.csv\n- patches.csv\n- pairwise-matches.csv\n- mosaic-ground-truth.pgm\n- mosaic-estimated.pgm\n",
        options.patch_width,
        options.patch_height,
        result.patches.len(),
        estimated,
        result.edges.len(),
        result
            .edges
            .iter()
            .filter(|edge| edge.base_accepted)
            .count(),
        result.edges.iter().filter(|edge| edge.accepted).count(),
        result.edges.iter().filter(|edge| edge.provisional).count(),
        result
            .edges
            .iter()
            .filter(|edge| edge.cycle_confirmed)
            .count(),
        result.edges.iter().filter(|edge| edge.expanded).count(),
        components.len(),
        components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        components.first().map_or(0, Vec::len),
        components
            .iter()
            .map(Vec::len)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(","),
        options.sample_mode,
        options.max_features,
        options.jobs,
        result.runtime_seconds,
    );
    fs::write(output.join("mosaic-report.txt"), report)?;
    Ok(())
}

struct SummaryRow {
    run_id: String,
    identity: String,
    seed: u64,
    output_dir: PathBuf,
    patches: usize,
    pairwise_edges: usize,
    accepted_edges: usize,
    expanded_edges: usize,
    provisional_edges: usize,
    bad_accepted_edges: usize,
    estimated_patches: usize,
    linked_estimated_patches: usize,
    components: usize,
    nontrivial_components: usize,
    largest_component: usize,
    mean_angle_error: Option<f64>,
    max_angle_error: Option<f64>,
    mean_translation_error: Option<f64>,
    max_translation_error: Option<f64>,
    runtime_seconds: f64,
}

fn summary_row(
    run_id: &str,
    identity: &str,
    seed: u64,
    output: &Path,
    result: &SimulationResult,
    options: &MosaicOptions,
) -> SummaryRow {
    let components = connected_components(result.patches.len(), &result.edges);
    let (_, component_ids) = component_map(result.patches.len(), &result.edges);
    let bad = result
        .edges
        .iter()
        .filter(|edge| {
            if !edge.accepted {
                return false;
            }
            let truth = result.ground_truth[edge.b]
                .inverse()
                .compose(result.ground_truth[edge.a]);
            transform_angle_error_degrees(edge.transform_ab, truth) > options.audit_max_angle
                || transform_translation_error(edge.transform_ab, truth)
                    > options.audit_max_translation
        })
        .count();
    let linked: Vec<_> = result
        .poses
        .iter()
        .enumerate()
        .filter_map(|(index, pose)| {
            pose.filter(|_| components[component_ids[index] - 1].len() > 1)
                .map(|pose| (index, pose))
        })
        .collect();
    let angle_errors: Vec<_> = linked
        .iter()
        .map(|(index, pose)| transform_angle_error_degrees(*pose, result.ground_truth[*index]))
        .collect();
    let translation_errors: Vec<_> = linked
        .iter()
        .map(|(index, pose)| transform_translation_error(*pose, result.ground_truth[*index]))
        .collect();
    SummaryRow {
        run_id: run_id.to_owned(),
        identity: identity.to_owned(),
        seed,
        output_dir: output.to_path_buf(),
        patches: result.patches.len(),
        pairwise_edges: result.edges.len(),
        accepted_edges: result.edges.iter().filter(|edge| edge.accepted).count(),
        expanded_edges: result.edges.iter().filter(|edge| edge.expanded).count(),
        provisional_edges: result.edges.iter().filter(|edge| edge.provisional).count(),
        bad_accepted_edges: bad,
        estimated_patches: result.poses.iter().flatten().count(),
        linked_estimated_patches: linked.len(),
        components: components.len(),
        nontrivial_components: components
            .iter()
            .filter(|component| component.len() > 1)
            .count(),
        largest_component: components.first().map_or(0, Vec::len),
        mean_angle_error: mean(&angle_errors),
        max_angle_error: maximum(&angle_errors),
        mean_translation_error: mean(&translation_errors),
        max_translation_error: maximum(&translation_errors),
        runtime_seconds: result.runtime_seconds,
    }
}

fn write_batch_outputs(
    output: &Path,
    identities: &[String],
    seeds: &[u64],
    rows: &[SummaryRow],
    options: &MosaicOptions,
) -> AppResult<()> {
    let mut csv = String::from(
        "run_id,identity,seed,output_dir,patches,pairwise_edges,accepted_edges,expanded_edges,provisional_edges,bad_accepted_edges,estimated_patches,linked_estimated_patches,components,nontrivial_components,largest_component,mean_angle_error_deg,max_angle_error_deg,mean_translation_error,max_translation_error,runtime_s,jobs,edge_min_corr,edge_base_min_corr,edge_min_inliers,edge_base_min_inliers,edge_max_hamming,edge_min_spread\n",
    );
    for row in rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{},{:.3},{:.3},{},{},{:.2},{:.2}\n",
            csv_escape(&row.run_id),
            csv_escape(&row.identity),
            row.seed,
            csv_escape(&row.output_dir.display().to_string()),
            row.patches,
            row.pairwise_edges,
            row.accepted_edges,
            row.expanded_edges,
            row.provisional_edges,
            row.bad_accepted_edges,
            row.estimated_patches,
            row.linked_estimated_patches,
            row.components,
            row.nontrivial_components,
            row.largest_component,
            optional_decimal(row.mean_angle_error),
            optional_decimal(row.max_angle_error),
            optional_decimal(row.mean_translation_error),
            optional_decimal(row.max_translation_error),
            row.runtime_seconds,
            options.jobs,
            options.edge_min_corr,
            options.edge_base_min_corr,
            options.edge_min_inliers,
            options.edge_base_min_inliers,
            options.edge_max_hamming,
            options.edge_min_spread,
        ));
    }
    fs::write(output.join("mosaic-batch-summary.csv"), csv)?;
    let estimated: Vec<_> = rows.iter().map(|row| row.estimated_patches).collect();
    let largest: Vec<_> = rows.iter().map(|row| row.largest_component).collect();
    let report = format!(
        "FT9201 mosaic batch validation\n==============================\n\nruns: {}\nidentities: {}\nseeds: {}\njobs: {}\nbad_accepted_edges_total: {}\nestimated_patches_min/median/max: {}\nlargest_component_min/median/max: {}\nruntime_s_mean: {:.2}\n\noutputs:\n- mosaic-batch-summary.csv\n- <identity>__seed-<seed>/mosaic-report.txt\n- <identity>__seed-<seed>/pairwise-matches.csv\n",
        rows.len(),
        identities.len(),
        seeds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        options.jobs,
        rows.iter().map(|row| row.bad_accepted_edges).sum::<usize>(),
        min_median_max(&estimated),
        min_median_max(&largest),
        rows.iter().map(|row| row.runtime_seconds).sum::<f64>() / rows.len().max(1) as f64,
    );
    fs::write(output.join("mosaic-batch-report.txt"), report)?;
    Ok(())
}

fn min_median_max(values: &[usize]) -> String {
    if values.is_empty() {
        return "0/0/0".to_owned();
    }
    let mut ordered = values.to_vec();
    ordered.sort_unstable();
    format!(
        "{}/{}/{}",
        ordered[0],
        ordered[ordered.len() / 2],
        ordered[ordered.len() - 1]
    )
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn maximum(values: &[f64]) -> Option<f64> {
    values.iter().copied().reduce(f64::max)
}

fn optional_decimal(value: Option<f64>) -> String {
    value.map(|value| format!("{value:.2}")).unwrap_or_default()
}

fn parse_seeds(value: &str) -> AppResult<Vec<u64>> {
    value
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| Ok(part.trim().parse()?))
        .collect()
}

fn safe_name(value: &str) -> String {
    let value: String = value
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    value.trim_matches('_').to_owned()
}

fn csv_escape(value: &str) -> String {
    if value.contains([',', '"', '\n']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fvc_and_subject_finger_identities() {
        assert_eq!(
            identity_from_path("FVC2002_DB3_B", Path::new("101_2.tif")),
            "FVC2002_DB3_B:101"
        );
        assert_eq!(
            identity_from_path("dataset", Path::new("subject_thumb_3.png")),
            "dataset:subject_thumb"
        );
    }

    #[test]
    fn parses_seed_lists_and_safe_names() {
        assert_eq!(parse_seeds("1, 2,3").unwrap(), [1, 2, 3]);
        assert_eq!(safe_name("FVC2002_DB3_B:101"), "FVC2002_DB3_B_101");
    }
}
