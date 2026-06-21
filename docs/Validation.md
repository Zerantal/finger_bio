# FT9201 Matching Validation Protocol

This protocol is for validating the open matching path before wiring it into a
real enrollment/authentication flow. The goal is to measure whether the current
local-feature, RANSAC, overlap-correlation, and subtemplate graph approach is
reliable across more than one lucky fingerprint image.

For a Mermaid flowchart of the current algorithm, see `docs/Algorithms.md`.

Do not commit source datasets, generated patches, or biometric captures.

## Current Candidate Configuration

Use this as the current baseline for mosaic simulation:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir ~/tmp/ft9201-mosaic-ncc-relaxed \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 2 \
  --edge-base-min-inliers 3 \
  --edge-max-hamming 40 \
  --edge-min-spread 8 \
  --edge-min-geometry 40 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5 \
  --edge-min-corr 0.60 \
  --edge-base-min-corr 0.75 \
  --spectral-weight 20 \
  --spectral-max-distance 0.8 \
  --expand-components \
  --expand-min-support 2 \
  --expand-min-inliers 2 \
  --expand-max-hamming 64 \
  --expand-min-geometry 40 \
  --expand-min-neighbor 0.25 \
  --expand-max-residual 4.5 \
  --expand-min-corr 0.60 \
  --jobs 16 \
  --chunksize 8 \
  --no-descriptor-visuals
```

Known single-sample result: `18/435` accepted edges, `23/30` placed patches,
largest component size `7`, and zero bad accepted edges by synthetic
ground-truth audit on one FVC2002 DB3 B image.

## Metrics

For every `mosaic-sim` run, collect:

- `accepted_edges / pairwise_edges`
- bad accepted edges by synthetic audit:
  - bad if `gt_angle_error_deg > 5` or `gt_translation_error > 8`
- `estimated_patches / patches`
- `largest_component`
- `nontrivial_components`
- `mean_angle_error_deg` and `max_angle_error_deg`
- `mean_translation_error` and `max_translation_error`
- `source_capture_coverage` and `source_placed_coverage`
- `recoverable_coverage`: placed foreground divided by foreground observed by
  any sampled patch
- `reconstruction_iou` and `placement_precision`
- `largest_component_foreground_ratio`
- `qualified_patch_recall` for patches with at least 10% foreground
- accepted-edge distribution by `inliers`, `overlap_corr`, `geometry_score`,
  and `neighbor_consistency`

Primary success metric:

```text
bad_accepted_edges == 0
```

Secondary success metrics should prioritize fingerprint area rather than raw
patch count:

```text
source_placed_coverage and recoverable_coverage improve without bad edges
reconstruction_iou remains high
qualified_patch_recall improves
max linked-patch error <= 8 px and <= 5 degrees
```

Treat false edges as much worse than low coverage. A sparse correct graph is
useful; a dense corrupted graph is not.

## Phase 1: Smoke Matrix

Run a small matrix across several identities and seeds in one dataset.

Suggested first matrix:

```text
dataset: FVC2002_DB3_B
identities: 10
seeds: 1,2,3
patches: 30
```

Use `mosaic-batch` to run the matrix and write a single summary CSV:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir ~/tmp/ft9201-mosaic-batch-fvc2002-db3b \
  --identities 10 \
  --seeds 1,2,3 \
  --patches 30 \
  --jobs 16 \
  --chunksize 8
```

To force specific identities, repeat `--identity`:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir ~/tmp/ft9201-mosaic-batch-selected \
  --identity FVC2002_DB3_B:101 \
  --identity FVC2002_DB3_B:107 \
  --seeds 1,2,3 \
  --jobs 16
```

The batch command writes `mosaic-batch-summary.csv`, a short batch report, and
one normal `mosaic-sim` output directory per identity/seed.

Pass criteria:

```text
zero bad accepted edges in all runs
median estimated_patches >= 20/30
no run below 15/30 estimated patches unless the source image has poor ridge area
```

If this fails because of bad edges, tighten `--edge-min-corr`,
`--edge-max-hamming`, or `--edge-min-neighbor`. If it fails because of low
coverage but no bad edges, keep thresholds and improve candidate generation.

## Phase 2: Dataset Matrix

Repeat the smoke matrix across datasets:

```text
FVC2000_DB2_B
FVC2002_DB3_B
FVC2004_DB1_B or another available optical/capacitive set
```

Use the same command and thresholds. Do not retune per dataset unless the goal
is explicitly to compare tuning sensitivity.

Pass criteria:

```text
zero bad accepted edges across the matrix
median estimated_patches >= 18/30
at least 80% of runs estimate >= 15/30 patches
```

## Phase 3: Sensitivity Sweeps

After the baseline is stable, sweep one variable at a time:

- `--edge-min-corr`: `0.55`, `0.60`, `0.65`, `0.70`, `0.75`
- `--edge-max-hamming`: `32`, `40`, `48`
- `--max-features`: `32`, `48`, `64`, `96`
- patch count: `20`, `30`, `40`
- rotation range:
  - constrained: `--rotation-min -45 --rotation-max 45`
  - full: `--rotation-min -180 --rotation-max 180`

For each sweep, plot or tabulate:

```text
bad accepted edges
estimated patches
largest component
runtime
```

Only lower thresholds if the false-edge count remains zero or acceptably tiny
under the chosen security target.

## Phase 4: Enrollment Simulation

The mosaic graph is a diagnostic. The actual enrollment policy should select
subtemplates, not require one perfect mosaic.

Validate candidate enrollment behavior by converting each mosaic run into:

- selected subtemplates
- coverage estimate
- orientation diversity estimate
- held-out same-finger probes
- wrong-finger probes

This phase should answer:

```text
How many patches are needed before coverage is enough?
Does adding more patches improve same-finger recall without raising false accept?
Which selected-patch policy survives opposite orientation?
```

## Phase 5: Real FT9201 Captures

Use synthetic validation to choose a small number of candidate settings, then
test on real captures:

- same finger, same orientation
- same finger, varied orientation
- same finger, opposite orientation
- different finger
- ideally another person if available

Do not tune against one real capture set until the synthetic matrix is already
stable.

## Performance Plan

Current bottlenecks:

1. Pairwise matching is `O(n^2)` for `n` patches.
2. Feature extraction computes local normalization, Gabor enhancement, keypoints,
   descriptors, and spectral vectors per patch.
3. Overlap correlation adds a second image-space verification per pair.
4. Descriptor visual output is expensive and should be disabled for matrix runs.

Immediate runtime practices:

- Always use `--no-descriptor-visuals` for validation matrices.
- Keep `--patches 30` until the protocol is automated.
- Store output under `~/tmp` or `/tmp`.
- Use fixed `--seed` values so results are reproducible.

Implementation improvements worth doing next:

1. `mosaic-sim` and `mosaic-batch` support `--jobs` and `--chunksize`.
   Pairwise edge computation is parallelized across worker processes.

2. Cache per-patch enhanced images.
   The code already stores `enhanced_pixels` per patch. Keep this invariant and
   avoid recomputing Gabor images inside pairwise operations.

3. Add a cheap prefilter before full matching.
   Use patch-level descriptors such as orientation histogram, spectral summary,
   or coarse overlap plausibility to skip obviously unrelated pairs.

4. Overlap correlation is conditional.
   The tool computes `overlap_corr` only after an edge has at least the minimum
   inlier count and passes cheap residual/geometry checks. Initial timings still
   suggest feature extraction/Gabor work dominates total runtime.

5. The aggregate runner is `mosaic-batch`.
   It iterates identities/seeds and writes one summary CSV.

Suggested next coding milestone:

```text
Add component-supported promotion for provisional edges that do not yet close a
cycle, so coverage can improve without accepting isolated weak links.
```

Current provisional cycle-promotion smoke result:

```text
dataset: FVC2002_DB3_B
identities: 2
seeds: 1,2
bad_accepted_edges_total: 0
estimated_patches_min/median/max: 12/16/17
largest_component_min/median/max: 4/6/7
```

This confirms that cycle-based promotion can safely add some provisional edges,
but it does not yet recover enough coverage.

## Decision Gates

Proceed toward an enrollment/template prototype when:

```text
synthetic matrix has zero or near-zero bad accepted edges
median estimated_patches is consistently >= 18/30
real same-finger varied-orientation captures produce repeatable subtemplate hits
wrong-finger captures remain clearly below threshold
```

Pause descriptor work and revisit the model if:

```text
bad accepted edges appear under normal thresholds
same-finger coverage depends strongly on one dataset or one seed
overlap correlation rejects many visually correct real FT9201 matches
```
