# Topology regression evaluation

`topology-eval` evaluates topology extraction against a small coordinate-labelled
fixture set. The fixture file is safe to keep in the repository because it only
contains frame names, coordinates, tolerances, and expected outcomes. It does not
contain, copy, or derive fingerprint image pixels.

Run it against a local capture directory:

```sh
FT9201_CAPTURE_DIR=/path/to/private/pcap-enrollment-stitch
cargo run -- topology-eval \
  "$FT9201_CAPTURE_DIR" \
  --expectations docs/topology-regression-ft9201-example.csv \
  --output-dir /tmp/finger-bio-topology-eval
```

The command writes:

- `topology-eval.csv` — one row per expectation, with hard/endpoint/rejected/soft match counts and nearest distances.
- `topology-eval-report.txt` — a summary, command-line arguments, and failed expectations.

The command exits non-zero when any expectation fails, which makes it suitable
for local regression scripts. Because the FT9201 capture frames are private and
not committed, this is intentionally not a normal repository test.

## Expectation schema

```csv
case_id,frame,kind,x,y,tolerance,expected,notes
```

- `frame`: generated frame name such as `patch-016`.
- `kind`: `bifurcation`, `ending`, or `gap`.
- `x`, `y`: expected feature location in frame pixel coordinates.
- `tolerance`: maximum Euclidean pixel distance for a match.
- `expected`:
  - `accepted`: a hard topology event must exist within tolerance. For
    `kind=ending`, a dedicated endpoint record also satisfies this.
  - `absent`: no hard topology event may exist within tolerance. For
    `kind=ending`, no dedicated endpoint record may exist either.
  - `rejected`: no hard topology event may exist, and a topology rejection must exist within tolerance.
  - `soft`: a soft topology event must exist within tolerance. For
    `kind=ending`, a dedicated endpoint record also satisfies this.
  - `any`: any hard, endpoint, rejected, or soft event may satisfy the expectation.
  - `ordinary`: an ordinary endpoint must exist within tolerance.
  - `border`: a border-truncated endpoint must exist within tolerance.
  - `uncertain`: an uncertainty-truncated endpoint must exist within tolerance.

For bifurcations, `soft` matches both soft `junction` and `branch_anomaly`
events. For gaps, `soft` matches soft `continuation` events.

## Private capture policy

Keep only labels in the repository. Do not commit the raw/PGM/PNG frames from
real captures. Use local paths, ignored output directories, or `/tmp` for
evaluation artifacts.
