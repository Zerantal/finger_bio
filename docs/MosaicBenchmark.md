# Deterministic mosaic benchmark

`mosaic-benchmark` runs a fixed set of mosaic simulations and writes structured
metrics that can be compared before and after changes to feature extraction,
matching, topology, or stitching thresholds.

The benchmark uses local dataset paths supplied at runtime. No fingerprint image
data is stored in this repository.

Example:

```sh
FINGERPRINT_DATASET=/path/to/open/fingerprint-dataset
cargo run -- mosaic-benchmark "$FINGERPRINT_DATASET" \
  --output-dir /tmp/finger-bio-mosaic-benchmark \
  --suite core \
  --identities 3 \
  --seeds 1,2,3 \
  --patches 20 \
  --jobs 2 \
  --max-bad-accepted-edges 0
```

By default the command writes only benchmark-level CSV/report files. Add
`--run-artifacts` when you want each individual simulation directory to contain
the normal mosaic images and pairwise diagnostics.

## Suites

- `configured`: one deterministic case using the command-line options as
  supplied, with a deterministic `patch_order_seed` added if none was supplied.
- `core`: three descriptor-only cases:
  - `random-hybrid`
  - `random-structural`
  - `grid-hybrid`
- `descriptor-modes`: one deterministic random case for each descriptor mode.

Each generated case gets a deterministic `patch_order_seed` if one was not
provided, so changes in capture order do not accidentally hide matching
regressions.

## Outputs

- `mosaic-benchmark-summary.csv`: one row per case/identity/seed run.
- `mosaic-benchmark-gates.csv`: optional pass/fail thresholds.
- `mosaic-benchmark-report.txt`: aggregate metrics, command-line arguments, case
  definitions, and output inventory.

Important metrics to watch:

- `bad_accepted_edges`: false positive accepted overlaps. This should usually be
  zero for descriptor-only changes.
- `edge_precision`: accepted-edge correctness.
- `edge_recall`: how much true pairwise overlap evidence was recovered.
- `recoverable_component_recall`: whether the graph links the recoverable patch
  component.
- `reconstruction_iou`: coarse placement/mosaic quality.
- `qualified_patch_recall`: foreground-rich patches that made it into the placed
  reconstruction.

## Optional gates

All gates are opt-in. If any supplied gate fails, the command exits non-zero.

- `--min-edge-precision <value>`
- `--min-edge-recall <value>`
- `--max-bad-accepted-edges <count>`
- `--min-recoverable-component-recall <value>`
- `--min-reconstruction-iou <value>`
- `--min-qualified-patch-recall <value>`

For early topology/matching work, a useful first gate is often:

```sh
--max-bad-accepted-edges 0
```

That keeps the benchmark sensitive to dangerous false positives while still
allowing recall/coverage to improve iteratively.

## Baseline comparison

Use `mosaic-baseline-compare` to compare a new benchmark summary against a
previous baseline summary:

```sh
cargo run -- mosaic-baseline-compare \
  --baseline /path/to/baseline/mosaic-benchmark-summary.csv \
  --current /path/to/current/mosaic-benchmark-summary.csv \
  --output-dir /tmp/finger-bio-mosaic-baseline-compare \
  --max-bad-accepted-edge-increase 0 \
  --max-edge-recall-drop 0.02 \
  --max-reconstruction-iou-drop 0.02
```

The comparison matches rows by `case`, `identity`, and `seed`, then writes:

- `mosaic-baseline-comparison.csv`: per-run deltas and failures.
- `mosaic-baseline-comparison-report.txt`: aggregate summary, thresholds,
  command-line arguments, and failed rows.

Default comparison behavior is deliberately strict:

- missing baseline runs fail;
- new current runs fail;
- bad accepted edges may not increase;
- quality metrics may not drop unless an explicit drop tolerance is supplied.

Useful tolerances:

- `--max-bad-accepted-edge-increase <count>`
- `--max-edge-precision-drop <value>`
- `--max-edge-recall-drop <value>`
- `--max-recoverable-component-recall-drop <value>`
- `--max-reconstruction-iou-drop <value>`
- `--max-qualified-patch-recall-drop <value>`
- `--fail-on-graph-signature-change`
- `--allow-missing-runs`
- `--allow-new-runs`
