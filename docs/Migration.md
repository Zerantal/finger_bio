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
2. [ ] Port local normalization, Gabor filtering, orientation, and coherence.
3. [ ] Port keypoint and descriptor extraction.
4. [ ] Port descriptor matching, RANSAC, overlap correlation, and graph logic.
5. [ ] Recreate `mosaic-sim` and `mosaic-batch` in `finger-bio-cli`.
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

## Compatibility Policy

Algorithm ports do not need bit-for-bit floating-point equality, but changes
must be explained when they alter:

- extracted feature counts and locations;
- accepted, provisional, promoted, or rejected edge sets;
- synthetic transform errors;
- bad accepted edge counts;
- estimated patch coverage and component sizes.
