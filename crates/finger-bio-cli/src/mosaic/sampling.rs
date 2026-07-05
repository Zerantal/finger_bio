use super::*;

pub(super) fn sample_patches(
    options: &MosaicOptions,
    source: &SourceImage,
    image: &GrayImage,
    seed: u64,
) -> AppResult<Vec<RawPatch>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let grid_positions = if matches!(options.sample_mode, SampleMode::Grid) {
        Some(grid_centers(options, image)?)
    } else {
        None
    };
    let patch_count = options.patch_count(grid_positions.as_deref());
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
    let mut patches = Vec::with_capacity(patch_count);
    for index in 0..patch_count {
        let (center_x, center_y, rotation_degrees) = match options.sample_mode {
            SampleMode::Clustered => (
                base.0 + rng.gen_range(-options.center_jitter..options.center_jitter),
                base.1 + rng.gen_range(-options.center_jitter..options.center_jitter),
                rng.gen_range(-options.rotation_jitter..options.rotation_jitter),
            ),
            SampleMode::Grid => {
                let (center_x, center_y) = grid_positions
                    .as_ref()
                    .and_then(|centers| centers.get(index))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "grid sampler could only place {} patches in {} but {} were requested",
                            grid_positions.as_ref().map_or(0, Vec::len),
                            source.path.display(),
                            patch_count
                        )
                    })?;
                (center_x, center_y, 0.0)
            }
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

impl MosaicOptions {
    pub(super) fn patch_count(&self, grid_centers: Option<&[(f64, f64)]>) -> usize {
        self.patches.unwrap_or_else(|| {
            if matches!(self.sample_mode, SampleMode::Grid) {
                grid_centers.map_or(0, <[_]>::len)
            } else {
                30
            }
        })
    }

    pub(super) fn sample_step_x(&self) -> usize {
        self.sample_step_x
            .or(self.sample_step)
            .unwrap_or(self.patch_width)
    }

    pub(super) fn sample_step_y(&self) -> usize {
        self.sample_step_y
            .or(self.sample_step)
            .unwrap_or(self.patch_height)
    }
}

pub(super) fn grid_centers(
    options: &MosaicOptions,
    image: &GrayImage,
) -> AppResult<Vec<(f64, f64)>> {
    if image.width() < options.patch_width || image.height() < options.patch_height {
        return Err("source image is smaller than the requested patch size".into());
    }
    let step_x = options.sample_step_x();
    let step_y = options.sample_step_y();
    let half_width = (options.patch_width - 1) as f64 / 2.0;
    let half_height = (options.patch_height - 1) as f64 / 2.0;
    let max_x = image.width() - options.patch_width;
    let max_y = image.height() - options.patch_height;
    let mut centers = Vec::new();
    for origin_y in (0..=max_y).step_by(step_y) {
        for origin_x in (0..=max_x).step_by(step_x) {
            centers.push((origin_x as f64 + half_width, origin_y as f64 + half_height));
            if options.patches.is_some_and(|limit| centers.len() == limit) {
                return Ok(centers);
            }
        }
    }
    Ok(centers)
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

pub(super) fn clamp_u8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round_ties_even() as u8
}

pub(super) fn patch_to_source_transform(
    patch: &RawPatch,
    options: &MosaicOptions,
) -> SimilarityTransform {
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
