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

```sh
cargo run --release -p finger-bio-cli --bin finger-bio -- mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/finger-bio-mosaic \
  --patches 30 --jobs 16 --expand-components

cargo run --release -p finger-bio-cli --bin finger-bio -- mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/finger-bio-mosaic-batch \
  --identities 10 --seeds 1,2,3 --patches 30 --jobs 16
```

Each run emits sampled RAW/PGM patches, `patches.csv`, complete pairwise edge
diagnostics, ground-truth and estimated mosaics, and `mosaic-report.txt`. Batch
mode additionally writes the compatible validation summary CSV and aggregate
report.

Rust uses a deterministic seeded ChaCha RNG rather than Python's Mersenne
Twister. A seed is reproducible within the Rust implementation, but does not
select byte-identical patches to the same Python seed. Descriptor visualization
contact sheets remain available from the Python reference tool and have not
been migrated.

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
harness verifies patch bytes, every discrete edge/graph field, and all numeric
pairwise diagnostics, then writes `comparison-report.txt` with differences and
wall-clock runtimes. A four-patch smoke test currently passes with zero discrete
or numeric differences.

## Compatibility Policy

Algorithm ports do not need bit-for-bit floating-point equality, but changes
must be explained when they alter:

- extracted feature counts and locations;
- accepted, provisional, promoted, or rejected edge sets;
- synthetic transform errors;
- bad accepted edge counts;
- estimated patch coverage and component sizes.
