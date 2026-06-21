# FT9201 Matching Algorithms

This document describes the current experimental matching and validation
pipeline implemented by `finger-bio` and retained in
`tools/ft9201_patch_benchmark.py` as the Python compatibility reference.

## Mosaic Simulation Pipeline

```mermaid
flowchart TD
    A["mosaic-sim or mosaic-batch"] --> B["Choose source fingerprint identity"]
    B --> C["Sample N synthetic patches"]
    C --> D["Apply random center and rotation"]
    D --> E["Generate 64x80 grayscale patch"]
    E --> F["Estimate foreground confidence from RAW local contrast"]
    E --> G["Compute canonical normalization and Gabor response"]
    F --> H["Mask preprocessing diagnostics"]
    F --> I["Gate keypoint center and 17x17 support"]
    G --> I
    I --> J["Keypoints from canonical Gabor/Sobel response"]
    J --> K["Local ridge orientation"]
    K --> L["Binary ridge descriptor from unmasked Gabor image"]
    K --> M["Oriented spectral descriptor from unmasked Gabor image"]
    G --> N["Patch object"]
    H --> N
    L --> N
    M --> N
    N --> O["All patch pairs"]
    O --> P["Pairwise matching, optionally parallel with --jobs"]
    P --> Q["Edge acceptance and graph construction"]
    Q --> R["Pose graph / connected components"]
    R --> S["Write masks, mosaics, CSVs, report"]
    S --> T["Batch summary, if mosaic-batch"]
```

## Pairwise Edge Matching

```mermaid
flowchart TD
    A["Patch A and Patch B"] --> B["Match feature descriptors"]
    B --> C["Binary descriptor distance"]
    B --> D["Spectral distance as ranking hint"]
    C --> E["Candidate feature matches"]
    D --> E
    E --> F["RANSAC similarity transform"]
    F --> G["Inlier set"]
    G --> H["Compute cheap edge metrics"]
    H --> H1["inliers"]
    H --> H2["avg_hamming"]
    H --> H3["avg_spectral"]
    H --> H4["residual_rms"]
    H --> H5["inlier_spread"]
    H --> H6["overlap_ratio"]
    H --> H7["neighbor_consistency"]
    H --> I{"Cheap candidate?"}
    I -- "no" --> J["Skip image-space correlation"]
    J --> K["overlap_corr = 0"]
    I -- "yes" --> L["Warp ridge-enhanced overlap"]
    L --> M["Compute signed overlap_ncc"]
    M --> N["overlap_corr = abs(overlap_ncc)"]
    K --> O["Create MosaicEdge"]
    N --> O
```

The image-space correlation step is conditional. It only runs after cheap
descriptor/RANSAC checks indicate that the edge could plausibly pass either the
base-edge gate or the expansion-candidate gate.

## Edge Acceptance

```mermaid
flowchart TD
    A["MosaicEdge"] --> B{"Candidate gate"}
    B --> B1["inliers >= edge_min_inliers"]
    B --> B2["avg_hamming <= edge_max_hamming"]
    B --> B3["residual_rms <= edge_max_residual"]
    B --> B4["inlier_spread >= edge_min_spread"]
    B --> B5["overlap_corr >= edge_min_corr"]
    B1 --> C{"base_accepted?"}
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C
    C -- "no" --> D["Rejected edge"]
    C -- "yes" --> E{"Direct base gate"}
    E --> E1["inliers >= edge_base_min_inliers"]
    E --> E2["overlap_corr >= edge_base_min_corr"]
    E --> E3["geometry_score >= edge_min_geometry"]
    E --> E4["neighbor_consistency >= edge_min_neighbor"]
    E1 --> F{"directly accepted?"}
    E2 --> F
    E3 --> F
    E4 --> F
    F -- "yes" --> G["accepted = yes"]
    F -- "no" --> H["provisional = yes"]
    H --> I["Available for cycle/component confirmation"]
```

Current safer validation defaults split weak candidates from direct graph edges:

```text
edge_min_inliers       = 2
edge_base_min_inliers  = 3
edge_min_corr          = 0.65
edge_base_min_corr     = 0.75
edge_min_spread        = 8
```

This means a two-inlier edge may be recorded as useful evidence, but it cannot
directly enter the accepted pose graph. A three-inlier edge with only moderate
correlation may also remain provisional.

## Component Expansion

```mermaid
flowchart TD
    A["Accepted edge graph"] --> B["Find connected components"]
    B --> C["For each component with size >= 2"]
    C --> D["Compute relative poses inside component"]
    D --> E["Find candidate edges from component to outside patch"]
    E --> F{"Expansion candidate gate"}
    F --> F1["not already accepted"]
    F --> F2["inliers >= expand_min_inliers"]
    F --> F3["avg_hamming <= expand_max_hamming"]
    F --> F4["residual_rms <= expand_max_residual"]
    F --> F5["inlier_spread >= expand_min_spread"]
    F --> F6["overlap_corr >= expand_min_corr"]
    F --> F7["geometry and neighbor checks"]
    F1 --> G["Predict outside patch pose"]
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G
    F6 --> G
    F7 --> G
    G --> H["Group predictions by outside patch"]
    H --> I["Cluster predictions by angle/translation agreement"]
    I --> J{"Enough support?"}
    J --> J1["support >= expand_min_support"]
    J --> J2["strong support >= expand_min_strong_support"]
    J1 --> K{"promote edge(s)?"}
    J2 --> K
    K -- "yes" --> L["accepted = yes, expanded = yes"]
    K -- "no" --> M["remain provisional/rejected"]
    L --> B
```

## Provisional Edge Promotion

```mermaid
flowchart TD
    A["Direct accepted graph"] --> B["Build accepted-edge adjacency"]
    B --> C["Find provisional edges"]
    C --> D{"Promotion candidate gate"}
    D --> D1["inliers >= promote_min_inliers"]
    D --> D2["overlap_corr >= promote_min_corr"]
    D --> D3["inlier_spread >= promote_min_spread"]
    D --> D4["geometry_score >= promote_min_geometry"]
    D --> D5["neighbor_consistency >= promote_min_neighbor"]
    D1 --> E["Look for existing path between edge endpoints"]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    E --> F{"Path exists?"}
    F -- "no" --> G["Keep provisional"]
    F -- "yes" --> H["Compare path-predicted transform with edge transform"]
    H --> I{"Within angle and translation tolerance?"}
    I -- "yes" --> J["accepted = yes, cycle_confirmed = yes"]
    I -- "no" --> G
    J --> B
```

Provisional promotion currently only promotes edges that close a consistent
cycle in the already accepted graph. A small 2-identity x 2-seed smoke test
promoted correct edges without adding bad accepted edges, but coverage remains
conservative. The next improvement is component-supported promotion for
provisional edges that do not yet close a cycle.

## Batch Validation

```mermaid
flowchart TD
    A["mosaic-batch"] --> B["Select identities"]
    A --> C["Parse seed list"]
    B --> D["For each identity"]
    C --> E["For each seed"]
    D --> F["Run mosaic simulation"]
    E --> F
    F --> G["Write per-run outputs"]
    G --> G1["patches.csv"]
    G --> G2["pairwise-matches.csv"]
    G --> G3["mosaic-report.txt"]
    G --> G4["mosaic images"]
    F --> H["Audit accepted edges using synthetic ground truth"]
    H --> I["bad accepted edge if angle or translation error exceeds threshold"]
    I --> J["Append mosaic-batch-summary.csv row"]
    J --> K["Write mosaic-batch-report.txt"]
```

Primary validation gate:

```text
bad_accepted_edges_total == 0
```

Secondary validation targets:

```text
median estimated_patches >= 18/30
largest_component is large enough to show useful coverage
runtime is practical enough for multi-seed/multi-identity sweeps
```

## Output Files

```mermaid
flowchart LR
    A["mosaic-sim run"] --> B["patches.csv"]
    A --> C["pairwise-matches.csv"]
    A --> D["mosaic-report.txt"]
    A --> E["mosaic-ground-truth.pgm"]
    A --> F["mosaic-estimated.pgm"]
    G["mosaic-batch"] --> H["mosaic-batch-summary.csv"]
    G --> I["mosaic-batch-report.txt"]
    G --> A
```

Important `pairwise-matches.csv` columns:

```text
accepted
base_accepted
provisional
cycle_confirmed
expanded
inliers
avg_hamming
avg_spectral
residual_rms
inlier_spread
overlap_corr
neighbor_consistency
geometry_score
gt_angle_error_deg
gt_translation_error
```
