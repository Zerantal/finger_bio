# Descriptor Artifact Glossary

This glossary defines the legend terms used in the generated descriptor
artifacts under `descriptors/index.md` and `descriptors/<patch>/*.png`.

These terms describe diagnostic artifacts produced by the feature/topology
pipeline. They are not all equally strong matching evidence. In particular,
the soft topology and trace diagnostics are useful for debugging and
repeatability studies, but they are intentionally weaker than accepted hard
topology events.

The gallery labels use historical “ridge” terminology, but the topology channel
actually follows the selected Gabor polarity. By default, topology uses the
`bright-lines` channel, which inverts the Gabor image before topology
thresholding/skeletonization. Pass `--invert-topology-polarity` to use the
original `dark-lines` channel instead. Read “ridge” below as “selected
fingerprint line” unless the polarity has been calibrated against the source
imagery.

## Descriptor keypoints

### keypoint

A local descriptor anchor selected from the ridge-enhanced frame.

In the gallery this is drawn as a small yellow cross on the raw frame. A
keypoint has:

- a frame position, `x/y`;
- a local ridge-orientation axis, `angle`;
- a local orientation coherence score;
- binary and spectral descriptor payloads sampled around that orientation.

Keypoints are local ridge-texture anchors, not classic fingerprint minutiae.
A keypoint does not by itself mean “ending”, “bifurcation”, or “gap”.

## Hard topology events

Hard topology events are extracted from the hard Gabor-derived ridge-band
skeleton. They are intended to represent stronger topology evidence than soft
or trace-only diagnostics.

### ending + direction

A hard selected-line ending.

In the gallery this is drawn as a cyan cross with a short arrow. The cross marks
the endpoint location. The arrow shows the estimated outward direction of the
line course at that ending.

Endings near frame borders, poor-contact regions, or uncertainty can be
artifacts, so endpoint class matters; see the endpoint terms below.

### bifurcation arms

A hard selected-line bifurcation.

In the gallery this is drawn in red/pink. The cross marks the detected junction
location, and the short arrows show the estimated branch directions, or “arms”,
leaving the junction.

The intent is to capture one selected-line course splitting into multiple line
courses.
This is usually stronger overlap evidence than a generic texture match, provided
the bifurcation is repeatably detected in overlapping frames.

### gap

A hard candidate selected-line gap.

In the gallery this is drawn in green. A gap represents two aligned ridge-ending
observations that appear likely to be parts of the same line course separated
by a short break. When available, the line connects the two sides of the gap.

Gaps can be useful because low-resolution sensor captures often contain
apparent breaks that are not true fingerprint endings.

## Topology endpoints

These terms classify endpoints extracted from the hard topology skeleton. They
are drawn in the “Topology endpoints” tile.

### ordinary endpoint

An endpoint that appears internal to the usable fingerprint area.

This is drawn in cyan. It is the strongest endpoint class, but it can still be a
sensor/contact artifact if the ridge trace is incomplete.

### border endpoint

An endpoint that appears truncated by the frame boundary or usable-area boundary.

This is drawn in blue. It usually means “the ridge continues outside what this
small frame can see” rather than “the selected line genuinely ends here”.

Border endpoints should generally be treated cautiously as matching evidence.

### uncertain endpoint

An endpoint whose hard skeleton termination is explicitly marked as caused by
weak or uncertain ridge evidence.

This is drawn in magenta/purple. Current extraction keeps clear internal
terminations as ordinary endpoints even when the ridge tip is slightly grey or
fuzzy. Possible continuations across uncertain evidence are represented in the
soft topology overlay instead of downgrading the hard endpoint class.

Uncertain endpoints are especially useful for soft continuation diagnostics.

## Soft topology

Soft topology records weaker, more permissive topology hints. These are useful
for understanding missed hard events and for studying whether ambiguous features
repeat across overlapping frames. They should not be treated as equivalent to
accepted hard topology.

### continuation

A soft bridge between ridge fragments.

This is drawn in green, usually as a line between two nearby ridge pieces. It
indicates that the pipeline sees plausible evidence that two fragments may be
the same line course, even if the hard skeleton breaks there.

### junction arms

A soft junction-like topology hint.

This is drawn in magenta/purple. The arrows show possible branch directions at
an ambiguous junction. This is weaker than an accepted hard bifurcation because
it comes from relaxed or uncertain evidence.

### branch anomaly

A relaxed-skeleton junction candidate that may indicate a true weak bifurcation
or bridge, but is not yet trusted as hard topology.

This is drawn in yellow. Branch anomalies are exported and visualized so their
repeatability can be studied, especially around visually plausible bifurcations
that the hard skeleton misses. They are currently diagnostic/weak evidence, not
normal accepted topology support. Earlier builds also emitted ray-probe
branch-like texture hints; those were removed because they often corresponded to
ordinary neighbouring ridge texture rather than a repeatable topological event.

## Junction candidate diagnostics

The “Junction candidates” tile overlays candidate junction detections and the
hard topology events that were actually accepted. It also overlays sustained
branch directions for rejected junction-like candidates. This tile is for
debugging the candidate-to-accepted filtering step.

### candidate

A proposed hard-topology junction candidate before final acceptance.

This is drawn in orange, with orange arrows showing candidate
directions. It may or may not become an accepted topology event.

### rejected sustained arms

A rejected hard-topology junction candidate, drawn at its branch anchor with
orange sustained-arm arrows. These arms show the directions that were traced
far enough to be measured, even though the candidate failed one of the hard
acceptance gates.

### accepted bifurcation

A hard bifurcation that survived filtering and is present in
`topology-events.csv`.

In the “Junction candidates” tile this is drawn in red/pink so candidate
detections can be compared against the final accepted bifurcation set. Red/pink
arrows show the accepted bifurcation arm directions.

### accepted ending

A hard selected-line ending that survived filtering and is present in
`topology-events.csv`.

In the “Junction candidates” tile this is drawn in cyan so candidate detections
can be compared against the final accepted ending set. Cyan arrows show the
accepted ending direction.

## Orientation field diagnostics

The “Topology orientation field” tile overlays the local ridge/valley axis on
the Gabor topology image. These marks are line segments rather than arrows
because ridge orientation is axial: `theta` and `theta + pi` represent the same
course.

## Topology anchor descriptor diagnostics

The “Topology anchor descriptors” tile visualizes the topology-anchored
ridge-flow descriptors used by the Stage A/B anchor support diagnostics.

Accepted hard bifurcations and ordinary hard endings become descriptor anchors.
The tile draws the anchor and its branch/reference directions, then draws the
frame-covering anchor-relative sampling grid. Green cell marks show valid hard
ridge samples, and the small green line segment at each valid cell shows the
sampled ridge axis. Off-ridge, valley, out-of-frame, and weak-coherence cells do
not contribute to descriptor comparison and are not drawn in this tile.

## Trace junction candidate diagnostics

The “Trace junction candidates” tile is based on the older ridge-centre trace
mask diagnostic path. It is separate from the current hard-band skeleton path.
Use it as a comparison/debugging view, not as the primary topology result.

### trace candidate

A junction candidate found from the trace-mask diagnostic path.

This is drawn in orange. It indicates where the older tracing path sees a
possible junction-like structure.

### accepted bifurcation

Same meaning as above: a final accepted hard bifurcation from
`topology-events.csv`.

It is overlaid on the trace diagnostic tile so trace candidates can be compared
against the current accepted hard-topology events.

### accepted ending

Same meaning as above: a final accepted hard selected-line ending from
`topology-events.csv`.

It is overlaid on the trace diagnostic tile so trace candidates can be compared
against the current accepted hard-topology events.
