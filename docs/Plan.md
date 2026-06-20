# FT9201 User-Space Driver Plan

This project should move away from the current experimental kernel module and toward a user-space `libusb` implementation that can later become a proper `libfprint` driver.

The existing kernel module is useful as a reverse-engineering reference, but it is not the right long-term architecture. Fingerprint readers supported by `libfprint` are normally handled in user space, and the current module contains several runtime-safety risks while the FT9201 protocol is still only partially understood.

## Goals

- Safely understand the FT9201 USB protocol without risking kernel crashes.
- Produce reliable raw fingerprint image captures from the device.
- Document the initialization, power, finger-detect, capture, and image-transfer sequences.
- Build a user-space prototype around `libusb`.
- Convert the working prototype into a `libfprint` driver.
- Build an open small-patch matching path based on normalized ridge texture,
  rotation-aware local features, geometric verification, and multiple
  enrollment subtemplates.
- Avoid depending on a custom kernel module for normal operation.

## Non-Goals

- Do not continue developing the kernel module as the primary implementation.
- Do not attempt kernel upstreaming unless a hard kernel-side requirement is discovered.
- Do not focus on login integration until capture and matching work through `libfprint`.

## Current Understanding

The known device ID is:

```text
2808:93a9 Focal-systems.Corp FT9201Fingerprint
```

The existing code suggests the device uses vendor-specific USB control requests for setup and status, plus a bulk-in endpoint for image transfer.

Known or suspected requests from `ft9201.c`:

```text
0x1a  GET_SUI_VERSION
0x3a  READ_REGISTERS / AFE state
0x3b  WRITE_REGISTER / AFE state
0x34  START_CAPTURE_PROBABLY
0x35  CONFIGURE_BULK_TRANSFER_SIZE_PROBABLY
0x43  GET_SENSOR_INT_PORT_STATES
```

The current image path appears to:

1. Wait for sensor/MCU state to indicate data readiness.
2. Read AFE register `0x30` and expect `0xbb`.
3. Read AFE register `0x1d` and expect a finger-present value such as `0x01` or `0xa0`.
4. Send capture commands `0x34` with values `0xff` and `0x03`.
5. Configure bulk transfer with request `0x35`.
6. Bulk-read `width * height + 2` bytes.
7. Discard the first 2 bytes and treat the rest as grayscale image data.

These details need to be verified against real USB traces and real captures.

## Phase 1: Characterize the Device

Collect static USB information before sending any experimental commands.

Commands:

```sh
lsusb -d 2808:93a9
lsusb -d 2808:93a9 -v
```

Record:

- Bus and device address.
- Interface number.
- Endpoint addresses and packet sizes.
- Whether the device exposes only vendor-specific interfaces.
- Whether any kernel driver binds to the interface by default.
- Reported USB speed.

Add findings to a protocol notes document, for example `docs/Protocol.md`.

## Phase 2: Capture Known Windows Traffic

If possible, capture traffic from the official Windows driver. This is likely the fastest way to resolve unknown initialization and firmware behavior.

Recommended setup:

- Install USBPcap and Wireshark on Windows.
- Capture device traffic during plug-in, driver initialization, enrollment, verification, and failed scans.
- Save traces in a local research directory that is not committed if they contain personal biometric data.

Important sequences to identify:

- Device reset and first initialization.
- Firmware/configuration upload, if any.
- Power-state transitions.
- Finger-detect polling.
- Capture trigger.
- Bulk image transfer.
- Any post-capture cleanup.
- Error recovery after failed or partial captures.

Avoid committing captured fingerprint images or personally identifying biometric data.

## Phase 3: Build a `libusb` Probe Tool

Create a new user-space tool that reproduces the existing kernel driver's USB operations using `libusb`.

Suggested structure:

```text
tools/
  ft9201_probe.c
docs/
  Plan.md
  Protocol.md
```

The first version should support:

- Opening device `2808:93a9`.
- Claiming the correct interface.
- Reading SUI version.
- Reading and writing AFE registers.
- Reading sensor/MCU state.
- Triggering capture.
- Reading one bulk image frame.
- Saving raw image bytes to a file.

The tool should log every USB transfer:

- Direction.
- Request type.
- Request.
- Value.
- Index.
- Length.
- Return code.
- Returned bytes, where safe.

This gives a safer experimental loop than loading a kernel module.

## Phase 4: Validate Raw Image Capture

Once the tool can bulk-read frames, verify image dimensions and format.

Tasks:

- Confirm whether the sensor is really `64x80`, `96x96`, or variant-dependent.
- Determine whether the image is 8-bit grayscale or another packing.
- Confirm whether the first 2 bytes are always a header.
- Capture multiple swipes/touches and compare frame sizes.
- Save known-good raw samples outside the repository.
- Convert test frames to PNG for visual inspection.

Example conversion for an 8-bit grayscale `64x80` frame:

```sh
convert -size 64x80 -depth 8 gray:fingerprint.raw fingerprint.png
```

If the image appears rotated, mirrored, clipped, inverted, or contrast-poor, document the transform needed before `libfprint` integration.

## Phase 5: Make Capture Reliable

Before starting `libfprint`, the user-space tool should handle common runtime cases.

Required behavior:

- Timeout cleanly when no finger is present.
- Cancel safely on `Ctrl-C`.
- Recover from short bulk reads.
- Recover from stalls using `libusb_clear_halt` if needed.
- Close and release the interface cleanly.
- Avoid leaving the device in a state that requires Windows to recover it.

Useful diagnostics:

- A verbose mode for full transfer logging.
- A quiet mode for repeated capture testing.
- A command to dump key AFE registers.
- A command to reset or reinitialize the device.

## Phase 6: Design the Matching Pipeline

The Windows engine adapter appears to use a scale-space local-feature pipeline,
not conventional minutiae-only matching. Its strings reference Gaussian and
DoG pyramids, scale-space extrema, orientation assignment, descriptors, boolean
descriptor distance, RANSAC, and multiple subtemplates per finger.

Open implementation direction:

```text
raw 64x80 patch
  -> local intensity normalization
  -> ridge enhancement, likely Gabor/orientation-filter based
  -> local orientation/coherence estimation
  -> rotation-aware keypoints/descriptors
  -> descriptor matching
  -> RANSAC/similarity-transform verification
  -> score by inlier count, descriptor distance, transform consistency, quality
```

Enrollment should store multiple high-quality, non-duplicate subtemplates
rather than rely on a trusted stitched mosaic. Verification should compare the
live patch against stored subtemplates and accept if one or more matches pass
the geometric/score thresholds.

Normalization work items:

- Normalize local contrast so dry/wet/pressure differences do not dominate.
- Preserve ridge polarity or test both polarities.
- Produce a Gabor-enhanced image for visual and descriptor experiments.
- Estimate local ridge orientation and coherence.
- Make descriptors rotationally invariant by expressing each descriptor relative
  to either the local ridge orientation or a keypoint-assigned dominant
  orientation.
- Avoid border padding as a matching feature source; it creates artificial
  ridge endings.

Candidate feature approaches:

- Start with an experimental Python/CV-style pipeline using normalized/Gabor
  images and orientation maps.
- Test ORB/BRISK-like binary descriptors or a small custom descriptor over
  Gabor/orientation patches.
- Use RANSAC to reject false descriptor matches.
- Keep NBIS as a diagnostic for aggregated images, not as the primary
  single-patch matcher.
- Score verification against multiple enrollment subtemplates rather than a
  single best frame, but only count independently accepted subtemplate matches
  by default; naive aggregate scores over weak two-inlier evidence can accept
  wrong fingers.
- Build enrollment templates by selecting supported, non-duplicate
  subtemplates from the captured enrollment corpus. The first
  `template-build` experiment selected 11 of the 20 Windows enrollment frames;
  matching through that selected template gave 6/20 same-direction accepts,
  3/20 mixed-direction accepts, 2/20 opposite-direction accepts, and 0/20
  wrong-finger accepts under the current composite rule.
- Improve descriptor discrimination by downweighting frequent descriptors,
  rejecting low-entropy patches, adding ridge-frequency/phase information,
  testing multi-radius oriented patches, and checking local neighbor geometry.
- Add a descriptor audit/IDF stage:
  - measure how often each descriptor has close neighbors across enrollment
    frames
  - reject or downweight descriptors that appear close to many corpus frames
  - preserve `descriptor_balance` and `patch_std` in feature CSVs
  - re-run same-finger and wrong-finger match sets after each weighting change
  - prefer weighted evidence as a secondary score; hard rejection of frequent
    descriptors can remove genuine same-finger evidence unless the cutoff is
    very mild
- Keep experimental descriptor modes available, but keep the random
  pair-comparison descriptor as the default for now. Initial `hybrid` and
  `profile` cell-stat descriptors reduced correct-finger recall and introduced
  wrong-finger accepts under current thresholds. The `context` descriptor
  removed wrong-finger accepts but was too brittle for same/opposite-direction
  recall when appended directly to descriptor Hamming distance.
- Next descriptor work should focus on:
  - selecting more discriminative binary comparison pairs from data
  - adding local neighbor-geometry/context checks as a secondary score
  - incorporating ridge frequency or phase features
  - improving robustness to 180-degree/opposite-direction finger placements
- Second-stage geometric diagnostics are now available in `match-dir`:
  `residual_rms`, `residual_max`, `overlap_ratio`, `neighbor_consistency`, and
  `geometry_score`. Initial runs show useful signal, but wrong-finger best
  candidates overlap weak genuine matches, so geometry should be a secondary
  feature for scoring/fusion rather than a standalone threshold.
- An offline rule evaluator exists as `tools/ft9201_score_eval.py`. On the
  current 60 same-finger / 20 wrong-finger sample set, the existing composite
  rule is still the best zero-false-accept rule at 15/60 true accepts. Relaxed
  rules can reach 20/60 true accepts with one false accept, which confirms that
  threshold tuning alone is not enough.
- A controlled patch benchmark exists as `tools/ft9201_patch_benchmark.py`.
  It samples synthetic `64x80` enrollment/probe pairs from external
  fingerprint datasets with known transforms and same/wrong labels. Use this
  before future descriptor changes to measure rotation, translation, contrast,
  and noise sensitivity without overfitting the small FT9201 capture set.
- `ft9201_patch_benchmark.py rotation-sweep` now tests descriptor
  rotational invariance as gallery retrieval. The default mode samples rotated
  probes from the original fingerprint around the same patch center, not from
  the already-cropped patch. A small FVC2002 DB3 B smoke test retrieved the
  correct source patch in 23/24 random rotations up to 30 degrees, but the
  current composite accept rule accepted only 10/24. This suggests
  descriptor/RANSAC ranking is more rotation-tolerant than the current
  authentication threshold.
- The rotation sweep supports `--jobs` process workers for larger benchmark
  runs. Trial choices and random seeds are generated before dispatch, so serial
  and parallel runs remain comparable.
- It also supports `--trials-per-bin` for stratified signed-rotation sweeps,
  which should be preferred when comparing descriptor performance by rotation
  angle.
- Patch benchmark commands support `--patch-width` and `--patch-height` so we
  can compare FT9201-sized `64x80` patches against larger synthetic windows and
  quantify how much rotation/cropping drives descriptor loss.
- `ft9201_patch_benchmark.py mosaic-sim` now tests whether multiple synthetic
  patches from one fingerprint can be stitched into a pose graph using only
  correlated descriptors and RANSAC-estimated pairwise transforms. It supports
  clustered overlap sampling and random enrollment-like sampling.
- Features now include a secondary oriented spatial-frequency descriptor based
  on low-frequency DCT magnitudes from the ridge-aligned local patch. It is
  diagnostic by default and can be enabled as a matching hint with
  `--spectral-weight` and `--spectral-max-distance`.
- `mosaic-sim` now has component expansion for enrollment-style patch graphs:
  after strict accepted edges create small components, weaker candidate edges
  can add a new patch only when multiple edges into the same component predict a
  consistent pose. Spectral distance is used as secondary ranking evidence, not
  as the primary accept/reject rule.
- `mosaic-sim` also has a second-stage overlap-correlation verifier. After
  RANSAC proposes a transform, the tool compares overlapping ridge-enhanced
  pixels using polarity-insensitive normalized correlation. On the current
  random FVC2002 DB3 B sample, this allowed a relaxed two-inlier rule to place
  23/30 patches with zero bad accepted edges by synthetic ground-truth audit.
- A validation protocol now lives in `docs/Validation.md`. `mosaic-sim` supports
  parallel pairwise matching with `--jobs`, and `mosaic-batch` runs
  multi-seed/multi-identity synthetic matrices with one summary CSV.
- The current matching pipeline is diagrammed in Mermaid format in
  `docs/Algorithms.md`.
- Overlap correlation is now conditional: image-space verification only runs
  after cheap descriptor/RANSAC checks. Initial timings still suggest the
  Gabor/feature extraction path dominates runtime more than overlap correlation.
- The current safer graph policy separates candidate edges from direct base
  edges: weak edges may be marked provisional at `edge_min_corr`, while direct
  acceptance uses `edge_base_min_inliers` and `edge_base_min_corr`. Provisional
  cycle promotion is implemented and clean on a small 2x2 smoke test, but
  coverage remains conservative. The next matcher step is component-supported
  promotion for provisional edges that do not yet close a cycle.
- Next subtemplate work should focus on:
  - selecting complementary coverage, not just high pairwise support
  - suppressing duplicate/overlapping subtemplates without losing orientation
    coverage
  - using multi-subtemplate evidence as a controlled secondary score, while
    avoiding naive aggregate scores over weak matches
- A first coverage/orientation selector exists as `template-build
  --selection-mode diverse`. On a constrained 6-subtemplate template it matched
  the support selector on same/opposite/wrong tests and improved the
  mixed-orientation set from 1/20 to 2/20 accepts. Keep it, but treat it as a
  small enrollment-policy improvement rather than a matching breakthrough.

## Phase 7: Design the `libfprint` Driver

Once image capture and matching are reliable, port the protocol into a
`libfprint` driver.

Likely direction:

- Implement the device as a custom `FpDevice` rather than a plain
  `FpImageDevice`, unless a reliable aggregated-image path is discovered.
- Use `libfprint`'s USB helpers and asynchronous transfer model.
- Represent the FT9201 protocol as a small state machine:
  - open
  - initialize
  - wait for finger
  - trigger capture
  - bulk-read image
  - normalize image
  - extract local features
  - enroll/update/verify against subtemplates
  - deactivate/cleanup

Driver responsibilities:

- Claim the USB interface.
- Initialize the sensor.
- Detect finger presence.
- Capture a frame.
- Convert raw bytes into the internal normalized image/feature format.
- Manage enrollment subtemplates and verification scores.
- Handle cancellation, suspend/resume, disconnect, and errors.

## Phase 8: Upstream Preparation

Before proposing upstream support, prepare:

- Protocol notes with enough detail for maintainers to review.
- A clean commit series against current `libfprint`.
- No dependency on the experimental kernel module.
- No committed biometric samples.
- Tested behavior for open, close, enroll, verify, cancellation, and disconnect.
- Device metadata for `2808:93a9`.
- Notes about known chip variants, image dimensions, and firmware/config differences.

## Safety Notes

- Do not load the current kernel module on a machine you care about unless it has first been made safer.
- Do not run protocol experiments as root unless required by permissions.
- Prefer temporary udev rules or controlled permissions for `libusb` access.
- Keep raw fingerprint captures private and out of git.
- Treat Windows USB traces and raw images as sensitive research artifacts.

## Immediate Next Steps

1. Create `docs/Protocol.md` and record `lsusb -v` details. Done.
2. Add a `libusb`-based probe tool. Done.
3. Port only the known read/write/control-transfer helpers first. Done.
4. Verify register reads match the Windows capture and kernel module notes. Done.
5. Add single-frame capture and save raw output. Done.
6. Compare captured images against expected dimensions. Done.
7. Capture multiple enrollment-style samples in one initialized session. Done.
8. Start a minimal `libfprint` driver branch. In progress in `libfprint/`.

The first libfprint prototype is intentionally staged outside an upstream
checkout in this repository:

```text
libfprint/ft9201.c
libfprint/README.md
libfprint/meson-ft9201.patch
```

It ports the working probe sequence into an `FpImageDevice` driver. The local
machine currently lacks `meson` and `gusb` development headers, so full compile
testing needs those packages installed first.
