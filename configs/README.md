# Configuration Files for Frame Stitching

This directory contains TOML configuration files for customizing the behavior of the frame-stitch and mosaic-sim commands.

## Overview

The fingerprint frame stitching system uses configuration files to control how frames are matched and merged into mosaics. Parameters control:

- **Measurement thresholds**: How aggressively features are matched and transforms validated
- **Acceptance criteria**: Which edges (frame pairs) are accepted as valid connections
- **Expansion rules**: How unmatched frames are placed based on validated edges

## Configuration Profiles

### `default.toml`
**Purpose**: Shipped defaults matching finger_bio_core algorithms  
**Use case**: High-confidence matching with conservative thresholds  
**Key settings**:
- `base_min_correlation: 0.75` - Strict image overlap requirement
- `base_min_inliers: 3` - Require 3+ RANSAC matches
- Connectivity: ~3% of possible edges (frame-stitch result: 6/190 edges)

### `relaxed.toml`
**Purpose**: Improved connectivity for fragmented datasets  
**Use case**: Accepting more matches at the cost of some false positives  
**Key differences**:
- `base_min_correlation: 0.65` (was 0.75)
- `base_min_inliers: 2` (was 3)
- Lower geometry, neighbor, and spread thresholds
- Result: 3.3x more edges accepted (20/190 edges vs 6/190)

### `strict.toml`
**Purpose**: Maximum confidence filtering  
**Use case**: Extracting only the highest-quality matches  
**Key differences**:
- `base_min_correlation: 0.80` (was 0.75)
- `base_min_inliers: 4` (was 3)
- Enables cycle confirmation
- Disables provisional promotion and expansion

## Usage

### Frame-Stitch Command

```bash
# Use default configuration
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  frame-stitch <frame-directory> --output-dir <output>

# Use relaxed configuration (improved connectivity)
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  frame-stitch <frame-directory> --output-dir <output> \
  --params configs/relaxed.toml

# Use strict configuration (high confidence only)
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  frame-stitch <frame-directory> --output-dir <output> \
  --params configs/strict.toml
```

### Mosaic-Sim Command

```bash
# Use relaxed configuration
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  mosaic-sim <fingerprint-dataset> --output-dir <output> \
  --params configs/relaxed.toml
```

### Mosaic-Batch Command

```bash
# Run batch with relaxed parameters
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  mosaic-batch <fingerprint-dataset> --output-dir <output> \
  --params configs/relaxed.toml
```

## Configuration Structure

Each TOML file has two main sections:

### `[measurement]`
Controls feature matching and edge measurement thresholds:
- `min_inliers`: Minimum RANSAC inliers to measure edge
- `min_correlation`: Minimum NCC for image overlap
- `min_geometry`: Minimum geometry score (0-100)
- `min_neighbor`: Minimum neighbor consistency (0-1)
- `ransac_error`: Maximum pixel error for RANSAC
- `max_orientation_rms_degrees`: Maximum axial orientation disagreement across inliers
- `max_pair_distance_rms`: Maximum RMS distortion of pairwise inlier distances
- `corroboration_max_orientation_rms_degrees`: Relaxed orientation gate for edges that still
  require independent graph support
- `corroboration_max_pair_distance_rms`: Relaxed distance-rigidity gate for corroborated edges
- And 18 more parameters (see files for complete list)

### `[acceptance]`
Controls which edges are accepted in the graph:
- `base_min_inliers`: Inliers threshold for base acceptance
- `base_min_correlation`: Correlation threshold for base acceptance
- `cycle_confirm`: Enable graph consistency checking
- `promote_provisional`: Allow lower-quality edges if geometrically consistent
- `expand_components`: Allow frame placement based on transitive matches
- And 32 more parameters (see files for complete list)

Descriptor-only stitching uses two evidence tiers. Strict pairwise edges seed the graph. An edge
that passes only the corroboration gates remains provisional: it can close an already accepted
cycle, or help attach one new frame when at least two pose-consistent edges point to that frame
and at least one has the configured strong inlier count. A single provisional edge cannot grow a
component.

## Creating Custom Configurations

Start with `default.toml` and modify specific parameters:

```toml
[measurement]
# Make matching more permissive
min_correlation = 0.50  # Lower from 0.60
max_hamming = 50.0      # Raise from 40.0
ransac_error = 10.0     # Raise from 8.0

[acceptance]
# Accept more edges
base_min_inliers = 2    # Lower from 3
base_min_correlation = 0.60  # Lower from 0.75
promote_provisional = true   # Enable provisional edges
```

## Testing Parameter Changes

To evaluate parameter changes:

```bash
# Baseline (default)
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  frame-stitch frames --output-dir ~/test-default

# Check diagnostics
head -20 ~/test-default/frame-stitch-diagnostics.txt

# Alternative (relaxed)
cargo run --release -p finger-bio-cli --bin finger-bio -- \
  frame-stitch frames --output-dir ~/test-relaxed --params configs/relaxed.toml

# Compare edge acceptance
grep "EDGE EVALUATION" ~/test-default/frame-stitch-diagnostics.txt
grep "EDGE EVALUATION" ~/test-relaxed/frame-stitch-diagnostics.txt
```

## Parameter Tuning Guidelines

### Improving Connectivity
- Decrease: `base_min_correlation`, `min_geometry`, `min_spread`, `min_inliers`
- Increase: `max_hamming`, `ransac_error`
- Enable: `promote_provisional`, `expand_components`

### Improving Quality (Reducing False Positives)
- Increase: `base_min_correlation`, `min_geometry`, `min_inliers`
- Decrease: `max_hamming`, `ransac_error`
- Disable: `promote_provisional`, `expand_components`
- Enable: `cycle_confirm`
- Decrease: `max_orientation_rms_degrees`, `max_pair_distance_rms`

### Performance Considerations
- Fewer edges = faster computation
- Expanding components can slow down placements
- RANSAC error is a bottleneck for large descriptor sets

## Missing Parameters Default to Built-in Values

The configuration system gracefully handles incomplete files:
- Any field not specified in the TOML will use the finger_bio_core default
- This allows focusing config files on parameters that differ from defaults
- You only need to include parameters you want to change

Example minimal config:
```toml
[measurement]
min_correlation = 0.50

[acceptance]
base_min_correlation = 0.65
```

This would use relaxed correlation thresholds while keeping all other parameters at their defaults.

## Files Generated by Frame-Stitch

When running with any configuration, the command generates:
- `frame-stitch-diagnostics.txt` - Detailed edge analysis with applied thresholds
- `pairwise-matches.csv` - All edges ranked by score  
- `stitch-report.txt` - Summary of accepted edges
- `mosaic.pgm` - Output mosaic image
- `contact-sheet.pgm` - All frames in grid layout

The diagnostics file shows the actual parameter values used, making it easy to verify that your config was loaded correctly.
