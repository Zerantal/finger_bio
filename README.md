# finger_bio

Experimental Rust tooling for researching the FocalTech FT9201 USB fingerprint
sensor and for evaluating fingerprint-frame matching when each captured frame
covers only a small area of the finger.

The main goal is to determine whether a set of small captured frames can be
combined into a coherent descriptor/topology map. Matching is based on derived
features and geometric evidence; source-image comparison is not required for
the normal descriptor pipeline. Generated image artifacts are provided for
human inspection and debugging.

## Repository layout

```text
crates/finger-bio-core/   Shared preprocessing, descriptors, topology, matching,
                          graph placement, verification, and meta-feature logic
crates/finger-bio-cli/    The `finger-bio` command-line tools and diagnostics
crates/ft9201-protocol/   FT9201 USB protocol research helpers
configs/                  TOML stitching profiles
docs/                     Algorithm descriptions, validation notes, and reports
fixtures/                 Small compatibility/regression fixtures
libfprint/                Experimental libfprint driver prototype
firmware/                 Documentation/placeholders for local proprietary data
```

The project is not a finished fingerprint-recognition product. The FT9201
driver protocol is uncomplicated and documented but the matching algorithms are research/prototyping code. Without a working matching algorithm, the driver is not very useful! 

The Windows driver for the FT9201 does appear to upload a binary blob when device is connected (probably a firmware) which of course is not present in this repo. The blob will need to be extracted by end user using wireshark on the Windows driver (or possibly from the driver binaries).

## Building and testing

Requirements are Rust 1.85 or newer and the normal Cargo toolchain. Build the
workspace and run all tests with:

```sh
cargo test --workspace
cargo build --release --bin finger-bio
```

For faster iterative builds, the workspace provides a `fast` profile:

```sh
cargo build --profile fast --bin finger-bio
```

The command-line help lists all available commands and options:

```sh
target/release/finger-bio --help
```

## Command-line tools

All functionality is exposed through the single `finger-bio` binary:

| Command | Purpose |
| --- | --- |
| `frame-stitch` | Analyze real captured 64×80 frames, match frame pairs, build accepted pose components, and write diagnostic mosaics and reports. |
| `topology-eval` | Evaluate RidgeMap topology events against a coordinate-based expectations CSV. |
| `frame-verify` | Verify probe captures against a descriptor-only enrollment template. |
| `coverage-analyze` | Measure how a capture sequence spreads descriptor coverage. |
| `mosaic-sim` | Simulate partial-sensor enrollment by sampling patches from a full fingerprint image. |
| `mosaic-batch` | Run `mosaic-sim` for multiple identities/seeds. |
| `mosaic-benchmark` | Run deterministic regression cases and emit benchmark summaries. |
| `mosaic-baseline-compare` | Compare a benchmark summary against a saved baseline. |
| `default-stitch-config` | Print or write the generated default stitching TOML. |

### Real captured frames

```sh
cargo run --release --bin finger-bio -- frame-stitch \
  /path/to/capture-directory \
  --output-dir /tmp/finger-bio-frame-stitch
```

Inputs may be a capture directory or explicit RAW/PGM frame paths. A typical
run writes pairwise match CSVs, topology diagnostics, descriptor galleries,
pose/component reports, a diagnostic mosaic, and a layered TIFF. The generated
`descriptors/index.md` contains static galleries; `meta-features/index.html`
provides an interactive per-component layer viewer.

The current defaults are:

- `hybrid` descriptor mode for `frame-stitch`;
- RidgeMap-derived topology;
- Guo-Hall thinning;
- bright-line topology polarity;
- contact-blob promotion enabled;
- combined topology promotion available with
  `--enable-combined-topology-promotion`.

Useful diagnostic options include:

```sh
--ground-truth /path/to/frame-stitch-ground-truth.csv
--use-legacy-topology
--invert-topology-polarity
--disable-contact-blob-promotion
--params configs/strict.toml
```

The ground-truth file is used for evaluation/reporting only; it is not used to
choose matches during stitching.

### Synthetic mosaic validation

Run one deterministic simulation:

```sh
cargo run --release --bin finger-bio -- mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/finger-bio-mosaic-sim \
  --patches 20 \
  --sample-mode random \
  --descriptor-mode hybrid
```

Run a batch across identities and seeds:

```sh
cargo run --release --bin finger-bio -- mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/finger-bio-mosaic-batch \
  --identities 12 \
  --seeds 1,2,3 \
  --patches 20 \
  --sample-mode random \
  --descriptor-mode hybrid \
  --jobs 16
```

For reproducible regression runs, use `mosaic-benchmark`; compare its
`mosaic-benchmark-summary.csv` with `mosaic-baseline-compare`:

```sh
cargo run --release --bin finger-bio -- mosaic-baseline-compare \
  --baseline /path/to/baseline/mosaic-benchmark-summary.csv \
  --current /path/to/current/mosaic-benchmark-summary.csv \
  --output-dir /tmp/finger-bio-baseline-comparison
```

The benchmark reports precision, recall, bad accepted edges, component recall,
reconstruction IoU, qualified-patch recall, topology/contact-blob promotions,
and failed comparison gates.

## Configuration

`configs/default.toml`, `configs/strict.toml`, and `configs/relaxed.toml` are
starting points for the stitching measurement and graph-acceptance parameters.
The defaults can also be generated directly:

```sh
cargo run --release --bin finger-bio -- default-stitch-config
cargo run --release --bin finger-bio -- default-stitch-config \
  --output /tmp/default-stitch.toml
```

See [`configs/README.md`](configs/README.md) for the configuration sections
and [`docs/Algorithms.md`](docs/Algorithms.md) for the current pipeline.

## Validation and diagnostics

The project maintains small compatibility fixtures under
[`fixtures/compatibility`](fixtures/compatibility). The Rust implementation is
tested with deterministic unit/integration fixtures rather than relying on
private fingerprint captures.

Useful documentation includes:

- [`docs/Algorithms.md`](docs/Algorithms.md) — preprocessing, descriptors,
  RidgeMap topology, matching, promotion, placement, and artifacts;
- [`docs/Validation.md`](docs/Validation.md) — benchmark and regression
  methodology;
- [`docs/DescriptorArtifactGlossary.md`](docs/DescriptorArtifactGlossary.md) — meanings of topology and
  descriptor artifacts;
- [`configs/README.md`](configs/README.md) — stitching configuration profiles.

## Privacy and redistribution

Do not commit biometric captures, generated benchmark output, downloaded
fingerprint datasets, proprietary firmware, or Windows driver files. Keep
personal captures and local evaluation directories outside the repository (or
ignored by Git).

The FT9201 initialization data and related driver material may be proprietary.
Keep such files local and untracked unless redistribution rights are clear.

## License

The Rust workspace is licensed under LGPL-2.1-only as declared in
[`Cargo.toml`](Cargo.toml). See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)
for additional notices.
