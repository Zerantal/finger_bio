# finger_bio

Experimental user-space tooling for the FocalTech FT9201 USB fingerprint reader
and small-area fingerprint matching experiments.

This repository is intentionally separated from the old FT9201 kernel-module
prototype. It contains:

- `tools/`: libusb capture/probe tooling, preprocessing, feature extraction,
  patch benchmark, mosaic validation, and NBIS experiment helpers.
- `docs/`: protocol notes, validation plan, current algorithm flowcharts, and
  project roadmap.
- `libfprint/`: minimal libfprint image-driver prototype and local Meson patch.
- `firmware/`: documentation/placeholders for local proprietary init blobs.

## Privacy and Redistribution

Do not commit biometric captures, generated benchmark outputs, downloaded
fingerprint datasets, proprietary firmware blobs, or Windows driver files.

The FT9201 initialization blob is proprietary driver data. Keep it local and
untracked unless redistribution rights are clarified.

## Rust Workspace

The active migration target is a Cargo workspace:

```text
crates/finger-bio-core/
crates/ft9201-protocol/
crates/finger-bio-cli/
```

Build and test it with:

```sh
cargo test --workspace
cargo run -p finger-bio-cli
```

The Python tools remain temporarily as the compatibility reference. See
`docs/Migration.md` and `fixtures/compatibility/`.

Run a Python-versus-Rust preprocessing and feature extraction comparison with:

```sh
cargo run -p finger-bio-cli --bin preprocess-diff -- \
  /path/to/input.raw /tmp/finger-bio-preprocess-reference 64 80
```

## Quick Start

Build the libusb probe tool:

```sh
make -C tools
```

Run synthetic validation against a local fingerprint dataset:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir ~/tmp/ft9201-mosaic-batch \
  --identities 10 \
  --seeds 1,2,3 \
  --patches 30 \
  --jobs 16 \
  --chunksize 8 \
  --no-descriptor-visuals
```

See `docs/Validation.md` and `docs/Algorithms.md` for the current matching
pipeline and validation protocol.
