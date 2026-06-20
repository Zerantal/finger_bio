# Compatibility Fixtures

These fixtures freeze externally observable behavior from the Python reference
implementation before the Rust migration.

They contain commands, thresholds, aggregate metrics, and sanitized per-run
results. They do not contain fingerprint images, downloaded datasets, raw sensor
captures, proprietary firmware, or Windows driver files.

The FVC datasets remain external and must be acquired separately. Exact feature
and matching parity tests should be run locally against the same dataset and
seed. Runtime values are informational and are not correctness assertions.

## Fixtures

- `fvc2002-db3b-provisional/`: 10 identities x 3 seeds before cycle promotion.
- `cycle-promotion/`: targeted and 2 x 2 smoke results after provisional cycle
  promotion was implemented.
- `preprocessing/`: procedural 64x80 image and Python-reference output checksums.
