# FT9201 Probe Tool

`ft9201_probe` is a user-space `libusb` prototype for experimenting with the FT9201 USB protocol.

Build:

```sh
make -C tools
```

Useful commands:

```sh
tools/ft9201_probe status
tools/ft9201_probe init
tools/ft9201_probe wait
tools/ft9201_probe capture --output fingerprint.raw
tools/ft9201_probe capture-many --count 10 --output-dir captures
tools/ft9201_probe capture-slide --count 30 --duration-ms 3000 --output-dir captures
tools/ft9201_probe rearm-probe --count 5 --output-dir captures
python3 tools/ft9201_coverage.py capture --count 20 --output-dir captures
```

If the tool cannot open the device, check permissions on the current `/dev/bus/usb/<bus>/<device>` node. During development you can run the tool as root, or add a local udev rule that grants your user access to `2808:93a9`.

Example local udev rule:

```text
SUBSYSTEM=="usb", ATTR{idVendor}=="2808", ATTR{idProduct}=="93a9", MODE="0660", TAG+="uaccess"
```

The default firmware/config blob path is:

```text
firmware/ft9201-init-blob.bin
```

The blob is proprietary and ignored by git. See `firmware/README.md`.

Blob replay modes:

```sh
tools/ft9201_probe init --blob-mode dll-10432
tools/ft9201_probe init --blob-mode prefix-10408
tools/ft9201_probe init --blob-mode prefix-10408-pad-zero
```

`dll-10432` sends the full extracted on-disk DLL blob. `prefix-10408` stops before the bytes that differed from the Windows USB capture tail. `prefix-10408-pad-zero` sends a full 10432-byte upload but zeroes the relocation-looking tail.

## Multi-Sample Capture

`capture-many` initializes the reader once, waits for repeated finger placements, and writes samples to a timestamped subdirectory:

```sh
sudo ./tools/ft9201_probe capture-many --count 10 --output-dir captures
```

Each sample is saved as:

```text
sample-001.raw
sample-001.pgm
```

The `.raw` file is the exact 5120-byte 64x80 8-bit grayscale image with the `c5 c5` frame header stripped. The `.pgm` file is a viewable preview of the same image. `captures/` is ignored by git because these files contain biometric data.

When the tool is run with `sudo`, newly created capture directories and files are chowned back to the invoking sudo user using `SUDO_UID`/`SUDO_GID`, while keeping per-session directories private.

For an already initialized device:

```sh
sudo ./tools/ft9201_probe capture-many --no-init --count 5
```

## Coverage Mosaic

`ft9201_coverage.py` is a diagnostic enrollment-style experiment. It can run
`capture-many`, then estimate relative patch placement and write a contact
sheet, mosaic, and CSV placement table:

```sh
sudo python3 tools/ft9201_coverage.py capture \
  --count 20 \
  --output-dir captures
```

For an existing capture directory:

```sh
python3 tools/ft9201_coverage.py analyze captures/20260614-142120
```

Outputs are written into the capture directory:

```text
coverage-contact-sheet.pgm
coverage-mosaic.pgm
coverage-placements.csv
coverage-report.txt
```

`coverage-placements.csv` records each capture's estimated `x`, `y`, rotation,
parent frame, match score, quality proxy (`spread95`), and running coverage
score. The coverage score is a diagnostic area estimate, not a biometric match
score.

## Sliding Capture

`capture-slide` initializes the reader, waits for one finger-present event, then
captures repeated frames while you slowly slide the finger across the sensor:

```sh
sudo ./tools/ft9201_probe capture-slide \
  --count 30 \
  --duration-ms 3000 \
  --output-dir captures
```

Each run creates a timestamped directory containing:

```text
slide-001.raw
slide-001.pgm
slide-manifest.csv
```

The manifest records start/end timestamps and per-frame capture time. Start with
a very slow slide; at an estimated capture cadence around 5-12 frames/second,
roughly 20 mm/s or slower should give adjacent frames a chance to overlap.

For an already initialized device:

```sh
sudo ./tools/ft9201_probe capture-slide --no-init --count 30 --duration-ms 3000
```

Experimental mode: skip the post-frame auto-power/re-arm sequence between
sliding frames. This may determine whether the device can produce more than one
real image while the finger remains down:

```sh
sudo ./tools/ft9201_probe capture-slide \
  --no-auto-power \
  --count 30 \
  --duration-ms 3000 \
  --output-dir captures
```

Experimental mode: wait for a fresh `0x43` finger event before every sliding
frame. This tests whether slow motion can retrigger capture readiness without a
full lift/re-place cycle:

```sh
sudo ./tools/ft9201_probe capture-slide \
  --wait-each-frame \
  --count 10 \
  --duration-ms 6000 \
  --wait-timeout 1000 \
  --output-dir captures
```

## Re-Arm Probe

`rearm-probe` is an experiment for investigating whether the firmware can be
coaxed into another real capture while the same finger contact remains on the
sensor. It waits for one `0x43` event, captures repeated frames without the
normal post-frame auto-power sequence, dumps selected registers before and
after each attempt, then runs the normal auto-power sequence at the end:

```sh
sudo ./tools/ft9201_probe rearm-probe \
  --count 5 \
  --output-dir captures
```

Keep your finger down until the command finishes. Each run writes:

```text
rearm-registers.csv
rearm-frames.csv
rearm-001.raw
rearm-001.pgm
```

`rearm-frames.csv` includes simple image statistics. A large `spread95`
usually indicates real ridge data; a value near zero means the frame is blank
or almost blank. `rearm-registers.csv` records selected register values around
each capture attempt so we can compare valid and blank states.

Re-arm candidate modes can be tested with `--rearm-mode`:

```sh
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode capture-ready
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode init-regs
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode auto-power
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode auto-power-init-regs
```

The default mode is `none`, which intentionally performs repeated captures
without any inter-frame re-arm writes.

## Enrollment Pcap Extraction/Stitching

`ft9201_stitch.py` extracts the 20 enrollment frames from a USBPcap `.pcapng`
capture, writes each `64x80` frame as `.raw`/`.pgm`, creates a contact sheet,
and attempts a best-effort ridge-field mosaic:

```sh
python3 tools/ft9201_stitch.py \
  "/home/z/tmp/ft9201 - Insert Reader + Register First Fingerprint.pcapng" \
  --output-dir captures/pcap-enrollment-stitch
```

Outputs:

```text
frame-001.raw ... frame-020.raw
frame-001.pgm ... frame-020.pgm
contact-sheet.pgm
mosaic.pgm
stitch-report.txt
```

The mosaic is diagnostic only. The script uses normalized edge correlation over
small partial fingerprint patches; low-score joins should not be treated as a
reliable reconstructed fingerprint.

## NBIS Evaluation

`ft9201_nbis_eval` is an experimental helper that links against the patched
NBIS copy already built inside a local libfprint checkout. It runs the same
MINDTCT-style minutiae extraction path that libfprint uses for image devices
and can optionally Bozorth-score two extracted images.

Build it after building `/home/z/Work/libfprint`:

```sh
make -C tools ft9201_nbis_eval
```

If libfprint lives elsewhere:

```sh
make -C tools ft9201_nbis_eval \
  LIBFPRINT_DIR=/path/to/libfprint \
  LIBFPRINT_BUILD_DIR=/path/to/libfprint/build
```

Extract minutiae from raw FT9201 frames:

```sh
./tools/ft9201_nbis_eval extract captures/20260614-142120/sample-*.raw
```

Evaluate a mosaic:

```sh
./tools/ft9201_nbis_eval extract captures/20260614-142120/coverage-mosaic.pgm
```

Score two images with Bozorth3:

```sh
./tools/ft9201_nbis_eval score \
  captures/20260614-142120/coverage-mosaic.pgm \
  captures/pcap-enrollment-stitch/mosaic.pgm
```

Options:

```text
--ppi N       pixels per inch passed to NBIS; default 500
--partial     request perimeter-minutiae removal
--invert      invert grayscale before extraction
--hflip       horizontal flip before extraction
--vflip       vertical flip before extraction
--xyt FILE    write extracted x/y/theta/reliability/type rows
```

Early FT9201 results show individual `64x80` frames usually produce only
`0-1` minutiae, while mosaics can produce enough minutiae for Bozorth to score.
That makes NBIS useful for evaluating aggregated images, but not sufficient for
single-patch verification by itself.

## Preprocessing Experiments

`ft9201_preprocess.py` generates diagnostic PGM variants to test whether ridge
enhancement helps NBIS extract stable features:

```sh
python3 tools/ft9201_preprocess.py \
  captures/20260614-142120/sample-001.raw \
  --output-dir captures/preprocess-test
```

Generated variants include percentile stretch, local normalization, unsharp
masking, high-pass emphasis, an experimental eight-orientation Gabor filter
bank, inversion, simple upscaling, and border padding.
Feed the output into the NBIS helper:

```sh
./tools/ft9201_nbis_eval extract captures/preprocess-test/sample-001/*.pgm
```

For the open local-feature path, use the focused normalization mode:

```sh
python3 tools/ft9201_preprocess.py \
  --mode normalize \
  captures/20260614-142120/sample-001.raw \
  --output-dir captures/normalize-test
```

This writes:

```text
normalized.pgm   local mean/std normalized image
gabor.pgm        ridge-enhanced image
orientation.pgm  local ridge orientation, encoded modulo 180 degrees
coherence.pgm    local orientation confidence
```

`orientation.pgm` and `coherence.pgm` are intended for the next descriptor
step. Descriptors should be expressed relative to local ridge/keypoint
orientation so that matching is rotationally invariant.

Treat increases in minutiae count skeptically. Some transforms, especially
padding/borders, can create artificial features that do not improve matching.

`ft9201_coverage.py analyze` accepts either `sample-*.raw`/`frame-*.raw` or
`sample-*.pgm`/`frame-*.pgm`, so transformed frames can be staged into a
capture-like directory and mosaiced.

## Local Feature Extraction

`ft9201_features.py` is the first experimental implementation of the open
small-patch path inferred from the Windows engine adapter. It extracts
rotation-aware local ridge-texture features from each `64x80` patch.

```sh
python3 tools/ft9201_features.py extract \
  captures/20260614-142120/sample-001.raw \
  --output-dir captures/features-test
```

Each input gets an output directory containing:

```text
normalized.pgm
gabor.pgm
orientation.pgm
coherence.pgm
response.pgm
features.pgm
features.csv
```

`features.csv` contains keypoint position, local ridge orientation, response,
coherence, and a binary descriptor. Descriptors are sampled in the local ridge
orientation frame and canonicalized for the 180-degree ridge-orientation
ambiguity.

Experimental descriptor modes:

```sh
python3 tools/ft9201_features.py corpus \
  captures/pcap-enrollment-stitch \
  --descriptor-mode hybrid \
  --output-dir captures/corpus-features-hybrid
```

Modes:

```text
random   original 256-bit oriented patch pair-comparison descriptor
context  random descriptor plus an 80-bit nearby-keypoint layout summary
hybrid   128 random comparison bits plus structured cell mean/gradient bits
profile  mostly structured cell mean/gradient bits
```

Descriptor mode must match between corpus generation and probe extraction.
Current experimental results still favor `random`:

```text
random:   same-direction 8/20, opposite-direction 3/20, wrong-finger 0/20
context:  same-direction 2/20, opposite-direction 0/20, wrong-finger 0/20
hybrid:   same-direction 6/20, opposite-direction 3/20, wrong-finger 2/20
profile:  same-direction 4/20, opposite-direction 2/20, wrong-finger 1/20
```

So `context`, `hybrid`, and `profile` are kept for experiments, but `random`
remains the default. The context bits are discriminating but too brittle when
appended directly to the descriptor; they are a better candidate for a
secondary geometric/context score.

Descriptor-only matching plus a first geometric consistency check:

```sh
python3 tools/ft9201_features.py match \
  captures/features-test/sample-001/features.csv \
  captures/features-test/sample-002/features.csv
```

The match command reports descriptor matches and a RANSAC-style
rotation/translation inlier count. This is diagnostic only; thresholds are not
security decisions yet.

Analyze a whole enrollment corpus without trusting a stitched mosaic:

```sh
python3 tools/ft9201_features.py corpus \
  captures/20260614-142120 \
  --output-dir captures/feature-corpus-test
```

The corpus command extracts features for every `.raw`/`.pgm` frame in the
input directory, compares all frame pairs, keeps geometrically consistent
RANSAC inliers, then reports which features are repeatedly supported by other
frames.

Outputs:

```text
frames/<frame>/features.csv   per-frame descriptors and diagnostic maps
pairwise.csv                  all pair comparisons and inlier counts
feature-support.csv           per-feature repeated-match support
correlated-features.csv       features meeting --min-support
clusters.csv                  connected groups of correlated features
cluster-edges.csv             accepted inlier links used to build clusters
corpus-report.txt             short ranked summary
```

This is intended to discover stable local ridge-texture features across an
enrollment set. Treat `clusters.csv` as exploratory: repeated ridge texture can
chain false matches, especially if a cluster contains more than one feature
from the same source image. Use `duplicate_image_count` and
`max_features_per_image` to filter for cleaner candidate clusters.

The corpus mode defaults to stricter correlation than the raw pairwise matcher:
descriptor matches must be mutual, cluster-building only uses pairs with at
least `--cluster-min-inliers` and average inlier distance no greater than
`--cluster-max-hamming`, and accepted clusters are conflict-free by default
with at most one feature per source frame. Useful tuning options:

```text
--ratio N                    descriptor ratio test; default 0.85
--mutual / --no-mutual        require mutual best descriptor matches
--cluster-min-inliers N       pair must have this many RANSAC inliers
--cluster-max-hamming N       pair average inlier distance threshold
--edge-max-hamming N          individual edge distance threshold
--conflict-free-clusters      prevent same-frame cluster conflicts
```

Match a directory of captured frames against an existing corpus generated by
`corpus`:

```sh
python3 tools/ft9201_features.py match-dir \
  captures/20260614-232116 \
  captures/pcap-enrollment-stitch/corpus-features \
  --output-dir captures/match-dir-test
```

`match-dir` extracts probe features into `probes/<frame>/`, compares every
probe frame against every corpus frame under `CORPUS_DIR/frames/*/features.csv`,
and writes:

```text
all-matches.csv   every probe/gallery comparison, ranked per probe
best-matches.csv  rank-1 gallery frame for each probe
match-report.txt  short summary
```

The default acceptance rule is a diagnostic composite threshold derived from
the first same-finger/wrong-finger experiments:

```text
accept if:
  inliers >= 5 and avg_inlier_hamming <= 32
  or inliers >= 4 and avg_inlier_hamming <= 16
  or inliers >= 3 and avg_inlier_hamming <= 12
```

Use `--accept-rule simple` to restore the older
`--accept-min-inliers`/`--accept-max-hamming` behavior, or
`--accept-rule strict` for `--accept-strict-inliers` only.

`subtemplate-scores.csv` is an early multi-subtemplate diagnostic. It records
how many top-ranked corpus frames independently passed the accept rule, plus an
aggregate evidence score over the top `--multi-top` frames. Aggregate score is
not used for acceptance by default because weak two-inlier matches can
accumulate across unrelated fingers. To experiment with it, set
`--multi-min-score`; otherwise `multi_accepted` is controlled by
`--multi-min-accepted`.

`match-dir` also writes second-stage geometric diagnostics for every
probe/gallery comparison:

```text
residual_rms            RMS feature-position error after the RANSAC transform
residual_max            worst inlier feature-position error
overlap_ratio           sampled fraction of the transformed probe patch inside the gallery patch
neighbor_consistency    nearby-feature layout consistency after alignment
neighbor_hits           consistent neighboring features
neighbor_total          neighboring features tested
geometry_score          combined diagnostic score from inliers, hamming, residual, overlap, and neighbors
```

These fields are diagnostic and do not affect `accepted` yet. Initial tests
show useful signal, especially for stronger same-finger matches, but weak
same-finger and wrong-finger candidates still overlap. Treat them as columns to
analyze before turning them into thresholds.

## Synthetic Patch Benchmark

`ft9201_patch_benchmark.py` builds controlled patch-pair benchmarks from
external fingerprint datasets. The default patch size is the FT9201-sized
`64x80`. Keep source datasets and generated benchmarks outside the repository;
they contain biometric data.

Build a benchmark from one or more extracted dataset directories:

```sh
python3 tools/ft9201_patch_benchmark.py build \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  ~/Documents/fingerprint-datasets/FVC2000_DB2_B \
  --output-dir /tmp/ft9201-patch-bench \
  --identities 20 \
  --patches-per-identity 2
```

The build command writes:

```text
pairs.csv
benchmark-report.txt
patches/*.raw
patches/*.pgm
```

Each pair has a known `same` or `wrong` label. For same-finger pairs, the probe
patch is sampled from the same source fingerprint with a controlled transform.
For wrong-finger pairs, the probe patch is sampled from another identity.

Default scenarios include same-position, small rotations, larger rotation,
translation, low contrast, and Gaussian noise. Custom scenarios can be supplied
as:

```text
--scenario name:rotation_deg:dx:dy[:contrast[:brightness[:noise]]]
```

Example:

```sh
python3 tools/ft9201_patch_benchmark.py build \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-patch-bench-rot \
  --identities 10 \
  --patches-per-identity 2 \
  --scenario same:0:0:0 \
  --scenario rot10:10:0:0 \
  --scenario dx8:0:8:0
```

Evaluate a generated benchmark with the current local-feature matcher:

```sh
python3 tools/ft9201_patch_benchmark.py eval \
  /tmp/ft9201-patch-bench \
  --output-dir /tmp/ft9201-patch-bench-eval
```

Outputs:

```text
pair-results.csv
eval-report.txt
features/<patch>/...
```

The evaluator uses the same feature extractor, descriptor matching, RANSAC,
geometry diagnostics, and composite accept rule as `match-dir`. This benchmark
is intended to isolate descriptor sensitivity to controlled patch transforms;
real FT9201 captures are still needed for device-domain validation.

Test rotational invariance directly with a gallery-identification sweep:

```sh
python3 tools/ft9201_patch_benchmark.py rotation-sweep \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-rotation-sweep \
  --identities 20 \
  --patches-per-identity 1 \
  --trials 100 \
  --rotation-min -30 \
  --rotation-max 30 \
  --rotation-bin 5 \
  --jobs 8
```

`rotation-sweep` first builds a gallery of random enrollment patches. For each
trial, it picks one gallery patch, samples a rotated probe patch from the
original source fingerprint around the same center point, extracts features,
and matches the rotated probe against every gallery patch. This separates
descriptor retrieval from the stricter authentication accept rule.

Use `--jobs N` to split trial extraction and gallery matching across worker
processes for larger sweeps. `--chunksize N` controls how many trials are
batched per worker dispatch; the default is conservative.

Use `--patch-width` and `--patch-height` to test whether larger patches are
less sensitive to descriptor loss from rotation/cropping:

```sh
python3 tools/ft9201_patch_benchmark.py rotation-sweep \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-rotation-96x120 \
  --identities 20 \
  --patches-per-identity 1 \
  --patch-width 96 \
  --patch-height 120 \
  --rotation-min -180 \
  --rotation-max 180 \
  --rotation-bin 5 \
  --trials-per-bin 20 \
  --jobs 8
```

For cleaner per-rotation curves, use `--trials-per-bin` instead of `--trials`.
This samples each signed rotation interval evenly:

```sh
python3 tools/ft9201_patch_benchmark.py rotation-sweep \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-rotation-stratified \
  --identities 20 \
  --patches-per-identity 1 \
  --rotation-min 0 \
  --rotation-max 180 \
  --rotation-bin 5 \
  --trials-per-bin 20 \
  --jobs 8
```

The default `--rotation-source fingerprint` is the more realistic mode. It
samples from the original fingerprint image after applying the transform, so
new ridge content can enter at the patch borders. `--rotation-source patch`
rotates the already-cropped patch and is retained only for debugging.

Outputs:

```text
gallery.csv
rotation-sweep.csv
rotation-report.txt
```

Important columns:

```text
top1_correct_gallery    whether the best-ranked gallery patch is the source patch
top1_correct_identity   whether the best-ranked patch has the source identity
top_accepted            whether the current composite rule accepted the best-ranked match
correct_rank            rank of the real source patch
```

Smoke-test result on `FVC2002_DB3_B` with four identities, one patch each, and
three scenarios (`same`, `rot10`, `dx8`):

```text
same_accepts: 10/12
wrong_accepts: 0/12
by_scenario:
  same:  4/4 same, 0/4 wrong
  rot10: 2/4 same, 0/4 wrong
  dx8:   4/4 same, 0/4 wrong
```

Rotation-sweep smoke test on `FVC2002_DB3_B` with six gallery patches,
source-fingerprint rotation, and 24 random rotations in `[-30, 30]`:

```text
top1_gallery:              23/24
top1_identity:             23/24
top1_gallery_and_accepted: 10/24

by_abs_rotation:
  0-10 degrees:  top1_gallery=8/9, top1_gallery_and_accepted=6/9
  10-20 degrees: top1_gallery=9/9, top1_gallery_and_accepted=3/9
  20-30 degrees: top1_gallery=6/6, top1_gallery_and_accepted=1/6
```

This suggests the descriptor/RANSAC ranking is more rotationally robust than
the current accept threshold, at least on synthetic rotations of clean dataset
patches.

## Synthetic Mosaic Simulation

`mosaic-sim` tests whether randomly sampled patches from one source
fingerprint can be stitched together from descriptor correlations alone. It
knows the synthetic ground truth, so it can report how close the recovered
pose graph is to the real patch layout.

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-sim \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode clustered \
  --center-jitter 24 \
  --rotation-jitter 25 \
  --max-features 64
```

The command:

```text
1. chooses one source fingerprint
2. samples patches from the fingerprint
3. extracts local descriptors for every patch
4. matches every patch pair with descriptor matching plus RANSAC
5. keeps accepted pairwise transforms as graph edges
6. propagates a simple pose graph from the best-connected patch
7. writes estimated and ground-truth mosaics
```

`--sample-mode clustered` samples overlapping patches around one random center,
which is useful for testing whether the stitcher can recover a connected local
region. `--sample-mode random` samples independent centers across the valid
fingerprint area and rotations from `--rotation-min` to `--rotation-max`, which
is closer to enrollment behavior where the user is encouraged to vary placement
and orientation:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-random \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64
```

Outputs:

```text
patches/*.raw
patches/*.pgm
patches.csv
pairwise-matches.csv
mosaic-ground-truth.pgm
mosaic-estimated.pgm
mosaic-report.txt
descriptors/*-features.pgm
descriptors/*-descriptor-bits.pgm
descriptors/*-spectral.pgm
```

`pairwise-matches.csv` includes each estimated pair transform and its error
against the known synthetic transform. `patches.csv` includes per-patch pose
errors after graph propagation, plus `component_id` and `component_size`.
By default, each accepted-edge component with at least two patches is placed
independently for diagnostics; disconnected islands are not evidence that
their relative global positions were inferred. `mosaic-estimated.pgm` only
renders patches that were placed through accepted edges. If `components` is
high and `largest_component` is small, the accepted pairwise graph was
disconnected; reduce `--center-jitter`, increase
`--patch-width`/`--patch-height`, or relax edge thresholds to test whether
overlap is the limiting factor.

Relaxed graph-construction pass:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-random-relaxed \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 3 \
  --edge-min-geometry 50 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5
```

Cycle confirmation can also be enabled with `--edge-cycle-confirm`, but it only
helps once strong accepted edges already form alternate paths. In very sparse
random samples, there may be no cycles to confirm.

Component expansion treats spectral distance as a hint rather than a hard
gate. It starts from accepted components, then adds a patch only when multiple
candidate edges into the same component predict a consistent pose:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-expanded \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 3 \
  --edge-min-geometry 50 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5 \
  --spectral-weight 20 \
  --spectral-max-distance 0.8 \
  --expand-components \
  --expand-min-support 2 \
  --expand-min-inliers 2 \
  --expand-min-geometry 40 \
  --expand-min-neighbor 0.25 \
  --expand-max-residual 4.5
```

The overlap verifier adds a second-stage image check after RANSAC estimates a
candidate transform. It computes polarity-insensitive normalized correlation
over the overlapping ridge-enhanced pixels. This lets the simulator safely test
two-inlier edges that would otherwise be too risky:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-ncc-relaxed \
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
  --edge-min-corr 0.65 \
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
  --expand-min-corr 0.65 \
  --jobs 16 \
  --chunksize 8
```

`pairwise-matches.csv` records signed `overlap_ncc`, polarity-insensitive
`overlap_corr`, and `overlap_pixels`. The acceptance gate uses
`overlap_corr`, because some valid ridge-enhanced overlaps are polarity-flipped.

Use `mosaic-batch` for validation matrices across identities and seeds. It runs
the same simulation, writes one normal output directory per run, and aggregates
the key metrics into `mosaic-batch-summary.csv`:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-batch \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-batch-fvc2002-db3b \
  --identities 10 \
  --seeds 1,2,3 \
  --patches 30 \
  --jobs 16 \
  --chunksize 8
```

### Spectral Descriptor Gate

Every extracted feature now also carries a compact oriented spatial-frequency
descriptor computed from the same ridge-aligned local patch as the binary
descriptor. It stores low-frequency 2D DCT magnitudes, preserving coarse
frequency layout instead of collapsing energy into radial bands, and is written
to `features.csv` as `spectral`.

By default it is diagnostic only. Enable it as a secondary matching signal with
`--spectral-weight` and optionally reject local matches above
`--spectral-max-distance`:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-spectral \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 3 \
  --edge-min-geometry 50 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5 \
  --spectral-weight 20 \
  --spectral-max-distance 0.8
```

When `--spectral-weight` is non-zero, candidate feature ranking uses binary
descriptor distance plus weighted spectral distance. Edge thresholds and CSV
`avg_hamming` fields still use the raw binary descriptor distance, while
`avg_spectral` / `avg_inlier_spectral` expose the secondary spectral evidence.
This keeps spectral useful as a hint without making it a hard veto on otherwise
consistent geometry.

For each patch, `mosaic-sim` writes descriptor visual diagnostics by default:

```text
*-features.pgm          keypoint and local ridge-orientation overlay
*-descriptor-bits.pgm   contact sheet of binary ridge descriptors
*-spectral.pgm          contact sheet of oriented spectral descriptor grids
```

Use `--no-descriptor-visuals` to skip them, or
`--descriptor-visual-limit N` to cap how many features are shown per patch.

Evaluate candidate score rules across saved `match-dir` outputs:

```sh
python3 tools/ft9201_score_eval.py \
  same:single:/tmp/ft9201-geom-single \
  same:mixed:/tmp/ft9201-geom-multi \
  same:opposite:/tmp/ft9201-geom-opposite \
  wrong:wrong:/tmp/ft9201-geom-wrong \
  --output-dir captures/score-eval-test
```

Outputs:

```text
score-rules.csv
score-report.txt
```

The evaluator sweeps simple AND-style rules over inlier count, Hamming
distance, weighted inliers, geometry score, neighbor consistency, and
subtemplate evidence. It is intended for offline threshold exploration, not as
an authentication system.

Build a smaller enrollment template from a corpus:

```sh
python3 tools/ft9201_features.py template-build \
  captures/pcap-enrollment-stitch/corpus-features \
  --output-dir captures/template-test
```

`template-build` reads `pairwise.csv`, scores frames that have strong
geometrically verified links to other enrollment frames, and writes:

```text
template-frames.csv
template-report.txt
```

By default it only selects frames with at least some strong pairwise support,
keeps at most 12 subtemplates, and suppresses near-duplicates. A template can
then be used to limit matching to the selected subtemplates:

```sh
python3 tools/ft9201_features.py match-dir \
  captures/20260617-match_cand_single_direction \
  captures/pcap-enrollment-stitch/corpus-features \
  --template-csv captures/template-test/template-frames.csv \
  --output-dir captures/template-match-test
```

Initial supported-template result against the Windows enrollment corpus:

```text
selected enrollment subtemplates: 11/20
same-direction correct finger:    6/20 accepted
mixed-direction correct finger:   3/20 accepted
opposite-direction correct finger: 2/20 accepted
wrong finger:                     0/20 accepted
```

This is slightly lower recall than matching all 20 enrollment frames, but it
keeps the wrong-finger result at zero on the current tests and gives us a
cleaner multi-subtemplate object to tune.

The default selection mode is support-first. A diversity mode is available for
smaller templates where not every supported frame can be stored:

```sh
python3 tools/ft9201_features.py template-build \
  captures/pcap-enrollment-stitch/corpus-features \
  --selection-mode diverse \
  --max-subtemplates 6 \
  --output-dir captures/template-diverse-test
```

`--selection-mode diverse` still requires pairwise support by default, but its
greedy selector rewards new keypoint spatial bins, new ridge-orientation bins,
and new combined spatial/orientation bins. Useful tuning options:

```text
--spatial-x-bins N
--spatial-y-bins N
--orientation-bins N
--combined-orientation-bins N
--support-weight N
--spatial-weight N
--orientation-weight N
--combined-weight N
```

On the current corpus, `--max-subtemplates 12` selects the same 11 supported
frames in both modes. With `--max-subtemplates 6`, diversity changes the chosen
set and gives a small mixed-orientation improvement:

```text
6-frame support template:
  same direction:      5/20 accepted
  mixed direction:     1/20 accepted
  opposite direction:  2/20 accepted
  wrong finger:        0/20 accepted

6-frame diverse template:
  same direction:      5/20 accepted
  mixed direction:     2/20 accepted
  opposite direction:  2/20 accepted
  wrong finger:        0/20 accepted
```

Descriptor improvement ideas to test next:

```text
- reject low-entropy descriptors that match many corpus frames
- add descriptor distinctiveness/idf weighting from enrollment corpus frequency
- include local ridge-frequency or phase features, not only intensity comparisons
- use a larger or multi-radius oriented patch descriptor
- compare descriptors under small orientation perturbations around the ridge angle
- require consistency with nearby feature-pair geometry inside the same patch
```

Audit descriptor distinctiveness in an existing corpus:

```sh
python3 tools/ft9201_features.py descriptor-audit \
  captures/pcap-enrollment-stitch/corpus-features \
  --output-dir captures/descriptor-audit-test
```

Outputs:

```text
descriptor-audit.csv
descriptor-report.txt
```

The audit reports descriptor bit balance, nearest descriptor distance, and how
many other corpus frames contain a close descriptor. Descriptors with close
neighbors in many frames are likely generic ridge texture and should be
downweighted or rejected in a future matcher. New feature CSVs also include
`descriptor_ones`, `descriptor_balance`, and `patch_std`; older CSVs still
load, but `patch_std` will be zero until the corpus is re-extracted.

`match-dir` can use this corpus-frequency information:

```sh
python3 tools/ft9201_features.py match-dir \
  captures/20260617-match_cand_single_direction \
  captures/pcap-enrollment-stitch/corpus-features \
  --freq-filter \
  --freq-max-close-frames 18
```

Frequency options:

```text
--freq-close-distance N          Hamming distance used for corpus-frequency lookup
--freq-max-close-frames N        close-frame threshold for generic descriptors
--freq-filter / --no-freq-filter reject generic gallery descriptors before matching
--accept-min-weighted-inliers N  require IDF-style weighted inlier evidence
```

Initial results:

```text
--freq-filter --freq-max-close-frames 12:
  same finger, same orientation: 1/20 accepted
  wrong finger:                  0/20 accepted

--freq-filter --freq-max-close-frames 18:
  same finger, same orientation: 8/20 accepted
  wrong finger:                  0/20 accepted
```

So hard filtering is only useful at a very mild setting. A cutoff of 12 removes
too much genuine evidence. The more promising path is to keep the current
composite accept rule, record `weighted_inliers`, and experiment with a small
`--accept-min-weighted-inliers` threshold.
