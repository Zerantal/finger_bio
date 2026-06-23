# Rust Migration

The Python tools remain the executable reference implementation while the Rust
workspace is built incrementally.

## Step 1: Freeze Behavior

Completed:

- Cargo workspace and crate boundaries created.
- FT9201 protocol constants and frame-header behavior captured in tests.
- Current matching thresholds captured as shared Rust constants.
- Non-biometric compatibility fixtures recorded under `fixtures/compatibility/`.
- Original LGPL-2.1 license retained.

The fixtures intentionally reference an external FVC dataset. No biometric
images are stored in this repository.

## Planned Order

1. [x] Port image types and RAW/PGM handling to `finger-bio-core`.
2. [x] Port local normalization, Gabor filtering, orientation, and coherence.
3. [x] Port keypoint and descriptor extraction.
4. [x] Port descriptor matching, RANSAC, overlap correlation, and graph logic.
5. [x] Recreate `mosaic-sim` and `mosaic-batch` in `finger-bio-cli`.
6. [ ] Port the libusb probe to `ft9201-protocol` plus a USB transport crate/module.
7. [ ] Compare Rust output against frozen fixtures at every stage.

## Image API

`finger-bio-core::GrayImage` now provides:

- validated owned 8-bit grayscale pixels;
- headerless RAW decoding with explicit dimensions;
- automatic RAW versus P2/P5 PGM detection;
- PGM comments and non-255 maximum-value scaling;
- binary P5 encoding and file output;
- correct preservation of whitespace-valued first raster pixels.

The implementation has no third-party dependencies.

## Preprocessing API

`finger-bio-core::preprocess` now provides dependency-free Rust ports of:

- robust contrast stretching and local mean normalization;
- local mean/variance standardization;
- unsharp and high-pass filtering;
- Sobel gradient fields;
- structure-tensor ridge orientation and coherence;
- normalized Gabor kernel generation and edge-clamped convolution;
- strongest-response orientation Gabor banks.

A deterministic synthetic 64x80 test image is checked against frozen Python
reference checksums for standardization, orientation, coherence, and Gabor
outputs.

## Feature Extraction API

`finger-bio-core::features` now provides dependency-free Rust ports of:

- Sobel-response keypoint detection with coherence filtering and non-maximum
  suppression;
- bilinear sampling in the local ridge-orientation frame;
- axial (`theta` versus `theta + pi`) descriptor canonicalization;
- packed random, context, hybrid, and profile binary descriptors;
- ridge-aligned 24-value spectral DCT descriptors.

`FeatureConfig` retains the Python reference defaults. `BinaryDescriptor`
stores packed bits for efficient matching and converts to the reference hex
format with `to_hex()`.

## Matching And Graph API

`finger-bio-core::matching` now provides:

- packed descriptor Hamming distance and spectral distance;
- ratio-tested, optionally mutual feature matching;
- deterministic orientation and feature-pair RANSAC hypotheses;
- transform composition, inversion, residuals, and overlap estimation;
- neighborhood consistency and transformed-image normalized correlation;
- the current composite geometry score.

`finger-bio-core::graph` provides a unified `measure_mosaic_edge()` operation
and the graph policy built on its output: strong acceptance, provisional cycle
promotion, multi-edge component expansion, transform propagation, and connected
components. Configuration defaults follow the current `mosaic-batch` defaults.

## Differential Harness

Run the Python and Rust preprocessing and feature extraction implementations
against the same RAW or PGM image with:

```sh
cargo run -p finger-bio-cli --bin preprocess-diff -- \
  /path/to/input.raw /tmp/finger-bio-preprocess-reference 64 80
```

The command retains Python reference intermediates in the output directory and
compares input, standardization, Sobel gradients, axial orientation, coherence,
orientation/coherence visualizations, and Gabor output. It also compares
keypoint order and location, descriptor bits, statistics, scores, and all
spectral values for random, context, hybrid, and profile modes. Quantized images
and descriptors require exact equality; floating-point fields use a `1e-10`
tolerance.

The Python exporter is intentionally temporary reference infrastructure. It is
not part of the target Rust runtime.

Compare pairwise matching and edge diagnostics for two images with:

```sh
cargo run -p finger-bio-cli --bin matching-diff -- \
  /path/to/first.raw /path/to/second.raw \
  /tmp/finger-bio-matching-reference 64 80
```

This checks tentative match ordering and distances, RANSAC inliers and
residuals, the recovered transform, neighborhood support, overlap ratio/NCC,
average Hamming distance, and geometry score.

## Mosaic CLI

The Rust `finger-bio` executable now provides `mosaic-sim` and `mosaic-batch`.
It decodes PGM, TIFF, PNG, JPEG, and BMP fingerprint images directly, samples
controlled partial-sensor patches, and performs feature extraction and all
pairwise edge measurements in parallel with Rayon. Pair collection remains
deterministically ordered regardless of worker count.

It also provides `frame-stitch`, `frame-verify`, and `coverage-analyze` for real captured
FT9201-sized (`64x80`) enrollment frames stored as raw or PGM files. These
commands accept either a capture directory or explicit frame paths and port the
existing Python diagnostic workflow into the Rust CLI:

- `frame-stitch` writes `contact-sheet.pgm`, `mosaic.pgm`, and
  `stitch-report.txt`.
- `frame-verify` builds a descriptor-only template from graph-supported
  and complementary enrollment frames and writes per-probe, per-subtemplate,
  and template-selection CSVs. Its default coverage policy keeps supported
  frames first, then adds the highest-quality isolated frames up to 18
  subtemplates; use `--template-selection supported` for the Stage 4 policy.
  Verification also writes `descriptor-rarity.csv`. Rarity is an IDF-like
  enrollment-frame frequency weight and may only rescue a probe through two
  separately geometry-qualified subtemplate edges; it never turns one weak
  match into an acceptance. The four-inlier primary tier uses Hamming `<=14`
  after a broader cross-impression negative matrix exposed a borderline false
  accept at the earlier `<=16` setting. Hybrid verification also extracts an
  independent Profile descriptor view. This second view is deliberately only
  a bounded witness: one edge must have at least five inliers, average Hamming
  `<=16`, and pass the same pair-distance, residual, spread, neighborhood, and
  geometry gates. Profile corroboration and rarity rescue are not allowed.
  `profile-pairwise-verification.csv` records every witness edge, and
  `--no-profile-witness` reproduces the Stage 6 Hybrid-only policy.
- `coverage-analyze` writes `coverage-contact-sheet.pgm`,
  `coverage-mosaic.pgm`, `coverage-placements.csv`, and `coverage-report.txt`.

```sh
cargo run --release -p finger-bio-cli --bin finger-bio -- mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/finger-bio-mosaic \
  --patches 30 --jobs 16 --expand-components

cargo run --release -p finger-bio-cli --bin finger-bio -- mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/finger-bio-mosaic-batch \
  --identities 10 --seeds 1,2,3 --patches 30 --jobs 16

cargo run --release -p finger-bio-cli --bin finger-bio -- frame-stitch \
  captures/pcap-enrollment-stitch

cargo run --release -p finger-bio-cli --bin finger-bio -- frame-verify \
  captures/pcap-enrollment-stitch captures/verification-probes \
  --output-dir /tmp/finger-bio-verification

cargo run --release -p finger-bio-cli --bin finger-bio -- coverage-analyze \
  captures/pcap-enrollment-stitch --target-pixels 20000 --min-spread95 40
```

Each run emits sampled RAW/PGM patches, `patches.csv`, complete pairwise edge
diagnostics, ground-truth and estimated mosaics, and `mosaic-report.txt`. Batch
mode additionally writes the compatible validation summary CSV and aggregate
report.

`--sample-mode grid` now provides deterministic sliding-window sampling. It
starts with a patch whose top-left corner is at the source image origin, steps
right by `--sample-step-x` pixels, and wraps to the next row after reaching the
rightmost fully in-bounds patch. Each row starts `--sample-step-y` pixels lower.
`--sample-step` remains as a shared fallback for both axes. Grid mode keeps
rotations at `0` degrees and defaults the step sizes to the patch width/height
when not specified. If `--patches` is omitted in grid mode, the sampler now
walks the full in-bounds extent of the image.

Preprocessing intermediates are retained under `preprocessed/` as foreground
confidence, normalized, and Gabor-filtered PGMs. Normalized and Gabor
diagnostics are blended to neutral gray outside the estimated fingerprint
foreground. Keypoint centers and their 17x17 descriptor neighborhoods must
meet configurable confidence thresholds, while orientation, response, and
descriptor values continue to use the unmasked canonical images. This avoids
changing established descriptor bytes while preventing normalization from
manufacturing keypoints in flat perimeter regions.

The default diagnostic/verification mask now combines local contrast with
ridge periodicity at the expected eight-pixel wavelength. Weak mask pixels
must connect to a strong ridge seed and the result is eroded by two pixels so
single boundaries and peripheral smudges do not dominate overlap NCC. The
contrast mask remains the deliberately permissive keypoint proposal mask;
descriptor bytes therefore remain compatible while final image verification
uses only mutually supported cleaned foreground. Use `--no-ridge-foreground`
to compare the earlier contrast-only behavior or
`--foreground-erosion-radius` to tune the boundary margin.

Local standard deviation is only a signal-quality proxy: genuinely faint ridge
patches can be rejected along with background. Use `--no-foreground-mask` as a
control, or tune `--foreground-low-stddev`, `--foreground-high-stddev`,
`--min-foreground-center`, and `--min-foreground-support` for sensor data.
The current validated defaults are respectively `5`, `12`, `0.15`, and `0.25`;
they preserve more low-contrast ridge patches than the initial strict settings
without increasing bad accepted edges in the 30-run FVC2002 DB3-B batch.
`patches.csv` records per-patch `foreground_coverage`, and
`mosaic-report.txt` records the active settings and mean coverage.

Synthetic runs also project cleaned foreground masks back into the known
source-image coordinate system. `mosaic-report.txt` now records source capture
and placed coverage, recoverable sampled-foreground coverage, reconstruction
IoU, placement precision, largest-component foreground mass, and recall among
patches with at least 10% foreground. The same fields are included in
`mosaic-batch-summary.csv`; accepted-edge count is retained as a graph
diagnostic rather than used as a coverage proxy.

Masked NCC candidate, promotion, and expansion defaults are `0.60`; the
strong-edge correlation requirement remains `0.75`. This admits borderline
but mutually supported foreground overlaps without weakening the initial graph
anchors.

When descriptor visuals are enabled, `descriptors/`
contains the canonical grayscale Python-compatible PGMs plus annotated colour
PNGs:

- keypoint markers vary from red to green with coherence, with cyan ridge
  orientation strokes;
- descriptor bits use blue for zero, amber for one, and gray for padding;
- spectral coefficients use a perceptually ordered violet/teal/yellow palette.

Rust uses a deterministic seeded ChaCha RNG rather than Python's Mersenne
Twister. A seed is reproducible within the Rust implementation, but does not
select byte-identical patches to the same Python seed. Rust now emits the same
feature overlays, descriptor-bit contact sheets, and spectral contact sheets as
Python for `mosaic-sim`; batch mode can enable them with
`--descriptor-visuals`.

### Exact Rust/Python Comparison

Use the comparison harness when validating changes to mosaic matching or graph
policy:

```sh
python3 tools/compare_mosaic_implementations.py \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir ~/tmp/finger-bio-mosaic-compare \
  --patches 30 --jobs 16 --seed 1
```

Rust first writes a full-precision `patch-corpus.csv` and the sampled RAW
patches. Python replays that exact corpus instead of using its own RNG. The
harness verifies patch bytes, visualization PGM bytes, every discrete edge/graph
field, and all numeric pairwise diagnostics, then writes
`comparison-report.txt` with differences and wall-clock runtimes. Current smoke
tests pass with byte-identical visualization files and zero edge differences.

## Compatibility Policy

Algorithm ports do not need bit-for-bit floating-point equality, but changes
must be explained when they alter:

- extracted feature counts and locations;
- accepted, provisional, promoted, or rejected edge sets;
- synthetic transform errors;
- bad accepted edge counts;
- estimated patch coverage and component sizes.
