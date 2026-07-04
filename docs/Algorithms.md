# FT9201 Matching Algorithms

This document describes the current Rust `finger-bio` matching, diagnostic, and
validation pipeline. The important design constraint for real captured frames is
that stitching evidence comes from descriptors and derived topology, not from
comparing the source images directly. Image artifacts are emitted so humans can
debug the descriptor pipeline; they are not themselves enrollment evidence.

`frame-stitch` is the real-capture path. `mosaic-sim` and `mosaic-batch` are
synthetic validation paths used to check whether changes improve coverage
without admitting bad matches.

## Per-frame feature extraction and topology diagnostics

```mermaid
flowchart TD
    A["Input frame<br/>64x80 FT9201 grayscale"] --> A1["Persist frame copy<br/>output: patches/*.raw, patches/*.pgm"]
    A --> B["Normalize and ridge-enhance<br/>Gabor preprocessing"]
    B --> B1["output: preprocessed/*-normalized.pgm<br/>output: preprocessed/*-gabor.pgm<br/>gallery: Raw frame, Gabor"]
    A --> C["Foreground confidence<br/>local contrast / contact mask"]
    C --> C1["output: preprocessed/*-foreground.pgm<br/>gallery: Foreground confidence"]
    B --> D["Descriptor keypoints<br/>Gabor/Sobel ridge response"]
    C --> D
    D --> E["Binary + spectral descriptors<br/>local orientation-aware patches"]
    E --> E1["gallery: Descriptor keypoints<br/>gallery: Descriptor bits<br/>gallery: Spectral descriptors"]
    B --> F["Hard / relaxed / uncertain ridge evidence<br/>thresholded Gabor ridge bands"]
    F --> F1["gallery: Topology binary<br/>gallery: Topology uncertainty<br/>gallery: Topology evidence<br/>gallery: Topology orientation field"]
    F --> G["Hard topology skeleton<br/>skeletonize continuous hard ridge bands<br/>prune short terminal branches"]
    G --> G1["gallery: Skeleton overlay"]
    G --> H["Hard topology events<br/>endings, bifurcations, gaps"]
    H --> H1["output: topology-events.csv<br/>output: topology-endpoints.csv<br/>output: topology-junctions.csv<br/>output: topology-rejections.csv"]
    H --> H2["gallery: Hard topology events<br/>gallery: Topology endpoints<br/>gallery: Junction candidates<br/>gallery: Topology anchor descriptors"]
    D --> I["Trace-mask diagnostic<br/>older ridge-centre candidate path"]
    I --> I1["output: topology-trace-junctions.csv<br/>gallery: Trace mask overlay<br/>gallery: Trace junction candidates"]
    F --> J["Soft topology overlay<br/>continuations, uncertain junctions, branch anomalies"]
    G --> J
    J --> J1["output: topology-soft.csv<br/>gallery: Soft topology"]
    E1 --> K["Consolidated per-frame artifact"]
    H2 --> K
    I1 --> K
    J1 --> K
    K --> K1["output: descriptors/<patch>/*.png<br/>output: descriptors/flow/*.png<br/>output: descriptors/index.md<br/>output: descriptors/flow.md"]
```

The hard topology skeleton is currently built from the black ridge bands in the
hard Gabor-derived topology-binary image. This is intentionally more forgiving
than using only thin centre-line candidates: continuous hard ridge regions are
treated as hard topology candidates, then skeletonized into centre courses.
Short terminal branches near junctions are pruned so tiny, non-repeatable burrs
do not become strong topology events. Loops may remain in the skeleton for
diagnostics, but the current descriptor set does not emit an explicit loop
event.

Accepted hard bifurcations are additionally gated by the foreground/contact
mask. A bifurcation-like skeleton junction must sit inside a stable contact
region, not merely on a locally plausible skeleton split. Candidates that have
sustained branch geometry but fail this contact-interior check are exported as
`near_boundary` rows in `topology-rejections.csv` instead of becoming hard
topology anchors. This deliberately makes peripheral/rolled-finger bifurcations
weaker evidence; soft topology and rejection diagnostics still preserve them for
inspection.

`frame-stitch` uses `bright-lines` topology by default. This inverts the Gabor
image for topology extraction only, so the same dark-line skeleton logic can be
used to trace the opposite Gabor polarity. Pass `--invert-topology-polarity` to
select the original `dark-lines` topology channel. Descriptor keypoint selection
and descriptor sampling continue to use the original Gabor image in both modes.
This makes it possible to compare valley-like and ridge-like topology channels
without changing descriptor matching.

Soft topology is deliberately weaker evidence. It records continuations across
uncertain breaks, uncertain junctions, and `branch_anomaly` events found from
relaxed-skeleton junction candidates that are not accepted as hard topology.
`branch_anomaly` events are exported and drawn so we can study repeatability,
but they are excluded from the current soft-support score used in pairwise
hypothesis diagnostics.

## Real captured frame stitching

```mermaid
flowchart TD
    A["frame-stitch input directory<br/>captured FT9201 frames"] --> B["Load and index frames"]
    B --> B1["output: patch-corpus.csv"]
    B --> C["Per-frame extraction<br/>features + topology diagnostics"]
    C --> C1["outputs: patches/*, preprocessed/*,<br/>descriptors/index.md, descriptors/flow.md,<br/>descriptors/<patch>/*.png, descriptors/flow/*.png,<br/>topology-*.csv"]
    C --> D["All frame pairs"]
    D --> E["Descriptor matching + RANSAC<br/>similarity hypotheses"]
    E --> E1["output: hypothesis-pairwise.csv<br/>output: hypothesis-inliers.csv"]
    E --> F["Topology support audit<br/>hard events + endpoints + soft events under each transform"]
    F --> F1["output: topology-pairwise.csv<br/>output: topology-anchor-pairwise.csv<br/>output: hypothesis-soft-matches.csv<br/>output: hypothesis-endpoint-matches.csv<br/>output: hypothesis-anchor-descriptor-matches.csv"]
    E --> G["Edge measurement and acceptance<br/>descriptor-only for real captures"]
    F --> G
    G --> G1["output: pairwise-matches.csv"]
    G --> H["Pose graph components<br/>accepted, provisional, expanded, cycle-confirmed edges"]
    H --> H1["output: patches.csv<br/>output: frame-stitch-diagnostics.txt"]
    H --> I["Compose diagnostic mosaics<br/>from accepted poses"]
    I --> I1["output: contact-sheet.pgm<br/>output: mosaic.pgm<br/>output: mosaic-layers.tiff<br/>output: mosaic-normalized.pgm<br/>output: mosaic-gabor.pgm"]
    H --> J["Reports"]
    J --> J1["output: frame-stitch-report.txt<br/>output: stitch-report.txt"]
```

`frame-stitch-report.txt` is the full run summary, including evidence mode,
component counts, accepted/provisional/expanded edge counts, and the list of
generated artifacts. `stitch-report.txt` is the compact accepted-edge listing
ordered by edge score.

## Pairwise descriptor and hypothesis matching

```mermaid
flowchart TD
    A["Frame A descriptors"] --> C["Candidate descriptor matches"]
    B["Frame B descriptors"] --> C
    C --> C1["binary descriptor distance<br/>spectral descriptor ranking hint"]
    C1 --> D["RANSAC similarity transforms"]
    D --> D1["output: hypothesis-pairwise.csv<br/>one row per ranked transform"]
    D --> E["Inlier sets"]
    E --> E1["output: hypothesis-inliers.csv<br/>one row per inlier feature match"]
    D --> F["Cheap geometric metrics"]
    E --> F
    F --> F1["inliers<br/>avg_hamming<br/>residual_rms<br/>orientation_rms_deg<br/>pair_distance_rms<br/>quality"]
    F1 --> G["Best edge record"]
    G --> G1["output: pairwise-matches.csv"]
    D --> H["Apply transform to hard topology events, endpoints,<br/>and anchored ridge-flow descriptors"]
    H --> H1["output: topology-pairwise.csv<br/>ending/bifurcation/gap/ordinary-endpoint support"]
    H --> H2["output: hypothesis-endpoint-matches.csv<br/>matched endpoint pairs"]
    H --> H3["output: topology-anchor-pairwise.csv<br/>output: hypothesis-anchor-descriptor-matches.csv"]
    D --> I["Apply transform to soft topology events"]
    I --> I1["output: hypothesis-soft-matches.csv<br/>matched continuations/junctions"]
    H1 --> D1
    H2 --> D1
    H3 --> D1
    I1 --> D1
```

The hypothesis CSVs are intentionally broader than accepted edges. They preserve
near misses such as a transform with good topology support but weak descriptor
support, which is useful when improving coverage against known overlapping real
frames.

Important `hypothesis-pairwise.csv` fields include:

```text
a,b,edge_accepted,topology_anchor_confirmed,hypothesis_rank
inliers,avg_hamming,residual_rms,orientation_rms_deg,pair_distance_rms,quality
angle_deg,tx,ty
topology_support,topology_weighted_support,topology_combined_weighted_support
ending_support,bifurcation_support,gap_support
ordinary_endpoint_support,border_endpoint_matches,uncertain_endpoint_matches
mean_topology_error,mean_endpoint_position_error,mean_endpoint_direction_error_deg
anchor_descriptor_matches,anchor_descriptor_weighted_support
mean_anchor_descriptor_position_error,mean_anchor_descriptor_direction_error_deg
mean_anchor_descriptor_distance_deg
soft_anchor_support,soft_geometry_support
soft_continuation_support,soft_junction_support
soft_weighted_support,mean_soft_position_error,mean_soft_direction_error_deg
```

`topology_weighted_support` is the hard topology score only: endings and
ordinary endpoints count as 1, gaps as 2, and bifurcations as 3.
`topology_combined_weighted_support` adds calibrated hard-topology anchored
ridge-flow descriptor support:

```text
topology_combined_weighted_support =
    topology_weighted_support + 3.0 * anchor_descriptor_weighted_support
```

The combined score is diagnostic by default. When frame stitching is run with
`--enable-combined-topology-promotion`, a rejected descriptor-only edge may be
promoted if its descriptor transform is still plausible and the combined
topology score is high enough. The promotion path first requires the
descriptor-selected transform to have plausible combined topology support, then
also checks the retained RANSAC hypotheses for the same pair. If a lower-ranked
hypothesis has stronger combined topology support and still passes the
descriptor near-miss gates, that transform is used for the promoted edge. This
experimental path is intended for evaluating whether anchored ridge-flow support
can safely recover missed overlaps; the CSVs still report the hard topology and
anchor-descriptor components separately.

`topology-comparison.csv` / `topology-comparison.md` rank accepted and rejected
edges by this combined score. `topology-hypothesis-summary.csv` compares the
descriptor-selected transform with the RANSAC hypothesis that has the strongest
combined topology score for the same pair.

## Edge acceptance

```mermaid
flowchart TD
    A["RANSAC edge candidate"] --> B["Descriptor gate"]
    B --> B1["minimum inliers"]
    B --> B2["maximum average Hamming distance"]
    B --> B3["maximum residual RMS"]
    B --> B4["minimum inlier spread / geometry quality"]
    B --> B5["descriptor-only anchor-flow promotion gate"]
    B1 --> C{"base edge?"}
    B2 --> C
    B3 --> C
    B4 --> C
    C -- "yes" --> D["accepted edge"]
    C -- "no" --> J{"hard-topology anchored<br/>ridge-flow agrees?"}
    B5 --> J
    J -- "yes" --> K["accepted edge<br/>topology_anchor_confirmed=yes"]
    J -- "no" --> E
    C -- "no, but plausible" --> E["provisional / corroboration candidate"]
    C -- "no" --> F["rejected edge"]
    D --> G["output: pairwise-matches.csv<br/>accepted=yes, base_accepted=yes"]
    K --> G2["output: pairwise-matches.csv<br/>accepted=yes, topology_anchor_confirmed=yes"]
    E --> H["output: pairwise-matches.csv<br/>provisional/corroboration fields"]
    F --> I["output: pairwise-matches.csv<br/>accepted=no"]
```

For real captured frames the edge evidence mode is descriptor-only. Optional
image-space overlap correlation exists for legacy or synthetic evaluation modes,
but it is not the basis for accepting real enrollment frame stitches.

Important `pairwise-matches.csv` columns include:

```text
accepted
descriptor_geometry_accepted
base_accepted
relaxed_accepted
topology_anchor_confirmed
provisional
cycle_confirmed
expanded
descriptor_corroboration_candidate
inliers
avg_hamming
avg_spectral
residual_rms
inlier_spread
overlap_corr
neighbor_consistency
geometry_score
angle_deg
tx
ty
```

## Component expansion and graph diagnostics

```mermaid
flowchart TD
    A["Accepted edge graph"] --> B["Connected components"]
    B --> B1["output: patches.csv<br/>component assignment and estimated pose"]
    B --> C["Component-relative poses"]
    C --> D["Candidate outside-frame edges"]
    D --> E["Cluster predicted outside poses<br/>angle + translation agreement"]
    E --> F{"enough support?"}
    F -- "yes" --> G["promote edge(s)<br/>accepted=yes, expanded=yes"]
    F -- "cycle-consistent provisional" --> H["promote edge<br/>cycle_confirmed=yes"]
    F -- "no" --> I["remain provisional/rejected"]
    G --> B
    H --> B
    B --> J["diagnostic summaries"]
    J --> J1["output: frame-stitch-diagnostics.txt<br/>output: frame-stitch-report.txt"]
```

Expansion is conservative: weak descriptor matches can be retained as
provisional evidence, but they only enter the pose graph when independent
geometry or component support makes the transform consistent.

## Mosaic simulation and batch validation

```mermaid
flowchart TD
    A["mosaic-sim"] --> B["Choose source fingerprint identity"]
    B --> C["Sample synthetic 64x80 patches"]
    C --> D["Apply configured sampling mode<br/>random/context/hybrid etc."]
    D --> E["Run same descriptor extraction and matching"]
    E --> E1["outputs: patch-corpus.csv<br/>patches.csv<br/>pairwise-matches.csv<br/>mosaic-report.txt"]
    E --> E2["optional output: descriptors/*-features.{pgm,png}<br/>optional output: descriptors/*-descriptor-bits.{pgm,png}<br/>optional output: descriptors/*-spectral.{pgm,png}"]
    E --> F["Compare accepted edges to known ground truth"]
    F --> F1["bad accepted edge audit<br/>angle/translation error thresholds"]
    F --> G["diagnostic mosaics"]
    G --> G1["output: mosaic-ground-truth.pgm<br/>output: mosaic-estimated.pgm"]
    H["mosaic-batch"] --> A
    H --> H1["output: mosaic-batch-summary.csv<br/>output: mosaic-batch-report.txt"]
```

Primary batch safety gate:

```text
bad_accepted_edges_total == 0
```

Useful secondary coverage targets:

```text
median estimated_patches increases
largest_component increases
runtime remains practical for multi-seed / multi-identity sweeps
```

## Output file reference

| Artifact | Produced by | Purpose |
| --- | --- | --- |
| `patch-corpus.csv` | frame loading | Lists captured frames and corpus metadata. |
| `patches/*.raw`, `patches/*.pgm` | frame loading | Copy of each raw frame for diagnostics. |
| `preprocessed/*-foreground.pgm` | foreground estimation | Contact / usable-area confidence. |
| `preprocessed/*-normalized.pgm` | preprocessing | Normalized grayscale diagnostic. |
| `preprocessed/*-gabor.pgm` | preprocessing | Ridge-enhanced Gabor diagnostic. |
| `descriptors/<patch>/*.png` | per-frame extraction | 4x-upscaled per-frame diagnostic tiles. |
| `descriptors/flow/*.png` | per-frame extraction | Rust-rendered artifact-lineage flowchart image for each frame. |
| `descriptors/index.md` | per-frame extraction | Consolidated Markdown gallery for all frame diagnostic tiles. |
| `descriptors/flow.md` | per-frame extraction | Consolidated Markdown document embedding the rendered flowchart PNGs. |
| `topology-events.csv` | hard topology extraction | Hard endings, bifurcations, and gap events. |
| `topology-endpoints.csv` | hard topology extraction | Endpoint class and outward direction. |
| `topology-soft.csv` | soft topology extraction | Continuations, soft junctions, and branch anomalies. |
| `topology-junctions.csv` | hard topology extraction | Junction candidates and accepted hard topology context. |
| `topology-rejections.csv` | hard topology extraction | Rejected local bifurcation-like skeleton junctions. `near_boundary` means the branch geometry looked plausible but failed the contact-interior gate. `confidence` is branch topology support from sustained traced arms; `foreground_confidence` and `boundary_distance` report the stricter foreground/contact mask separately. |
| `topology-trace-junctions.csv` | trace diagnostic | Junction candidates from the older ridge-centre trace mask. |
| `topology-anchor-descriptors.csv` | topology-anchored ridge-flow audit | Frame-covering anchor-relative ridge orientation descriptors extracted around accepted hard bifurcations and ordinary hard endings. Only hard-ridge samples contribute. |
| `topology-pairwise.csv` | pairwise topology audit | Hard topology and endpoint support under accepted and rejected edge transforms. Ordinary endpoint matches contribute to aggregate topology support; border/uncertain endpoint matches are reported separately. |
| `topology-anchor-pairwise.csv` | topology-anchored ridge-flow audit | Per edge transform, reports compatible topology-anchor descriptor matches and mean descriptor distance. The optional combined-topology promotion path can promote a descriptor-only edge only when descriptor geometry is sane, selected-transform topology support is plausible, and the selected or a retained RANSAC hypothesis has enough combined hard-topology plus anchor-flow support. |
| `hypothesis-pairwise.csv` | RANSAC hypothesis audit | Ranked descriptor transforms with hard, endpoint, and soft topology support metrics. |
| `hypothesis-inliers.csv` | RANSAC hypothesis audit | Feature-level inlier details for each transform. |
| `hypothesis-soft-matches.csv` | soft topology audit | Soft-event matches under each transform. |
| `hypothesis-endpoint-matches.csv` | endpoint topology audit | Endpoint correspondences under each transform, including endpoint class, position error, direction error, and whether the match contributes hard support. |
| `hypothesis-anchor-descriptor-matches.csv` | topology-anchored ridge-flow audit | Individual topology-anchor descriptor correspondences for each RANSAC hypothesis. |
| `pairwise-matches.csv` | edge acceptance | Best pairwise edge metrics and accepted/provisional state. |
| `patches.csv` | pose graph | Estimated component and placement for each frame. |
| `frame-stitch-diagnostics.txt` | pose graph | Human-readable component and isolation diagnostics. |
| `frame-stitch-report.txt` | run report | Full real-capture frame-stitch summary. |
| `stitch-report.txt` | run report | Compact accepted-edge list. |
| `contact-sheet.pgm` | frame stitch composition | Diagnostic grid of input frames. |
| `mosaic.pgm` | mosaic composition | Diagnostic raw-frame mosaic from accepted poses. |
| `mosaic-layers.tiff` | mosaic composition | Multi-page transparent RGBA TIFF, one placed raw-frame mosaic layer per page for GIMP/editor inspection. |
| `mosaic-normalized.pgm` | mosaic composition | Diagnostic normalized mosaic. |
| `mosaic-gabor.pgm` | mosaic composition | Diagnostic Gabor mosaic. |
| `mosaic-ground-truth.pgm`, `mosaic-estimated.pgm` | mosaic simulation | Synthetic ground-truth and estimated mosaics. |
| `coverage-contact-sheet.pgm`, `coverage-mosaic.pgm` | coverage mode | Descriptor-coverage input grid and raw mosaic. |
| `coverage-mosaic-normalized.pgm`, `coverage-mosaic-gabor.pgm` | coverage mode | Diagnostic descriptor-coverage mosaics. |
| `coverage.csv` | coverage mode | Frame placement / coverage statistics. |
| `template-selection.csv` | template selection mode | Selected frames/descriptors for template experiments. |
| `descriptor-rarity.csv` | descriptor rarity mode | Descriptor frequency and rarity diagnostics. |
| `mosaic-batch-summary.csv` | batch validation | One row per synthetic validation run. |
| `mosaic-batch-report.txt` | batch validation | Aggregate synthetic validation report. |

The descriptor gallery currently contains these tiles when the underlying data
is present:

```text
Raw frame
Gabor
Foreground confidence
Descriptor keypoints
Hard topology events
Topology binary
Topology uncertainty
Topology evidence
Topology orientation field
Topology anchor descriptors
Skeleton overlay
Topology endpoints
Soft topology
Junction candidates
Trace mask overlay
Trace junction candidates
Descriptor bits
Spectral descriptors
```

Legend terms used in these tiles are defined in
[DescriptorArtifactGlossary.md](DescriptorArtifactGlossary.md).
