#!/usr/bin/env python3
"""Run Rust and Python mosaic-sim on one identical saved patch corpus."""

from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
import sys
import time
from pathlib import Path


DISCRETE_FIELDS = (
    "accepted",
    "base_accepted",
    "provisional",
    "cycle_confirmed",
    "expanded",
    "inliers",
    "overlap_pixels",
    "neighbor_hits",
    "neighbor_total",
)

NUMERIC_TOLERANCES = {
    "avg_hamming": 0.011,
    "avg_spectral": 0.00011,
    "residual_rms": 0.011,
    "inlier_spread": 0.011,
    "overlap_ratio": 0.0011,
    "overlap_ncc": 0.00011,
    "overlap_corr": 0.00011,
    "neighbor_consistency": 0.0011,
    "geometry_score": 0.011,
    "score": 0.011,
    "angle_deg": 0.011,
    "tx": 0.011,
    "ty": 0.011,
}


def read_edges(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as source:
        return {(row["a"], row["b"]): row for row in csv.DictReader(source)}


def common_arguments(patches: int, jobs: int) -> list[str]:
    return [
        "--patches", str(patches),
        "--sample-mode", "random",
        "--max-features", "64",
        "--spectral-weight", "20",
        "--spectral-max-distance", "0.8",
        "--edge-min-inliers", "2",
        "--edge-base-min-inliers", "3",
        "--edge-max-hamming", "40",
        "--edge-max-residual", "4.5",
        "--edge-min-spread", "8",
        "--edge-min-geometry", "40",
        "--edge-min-neighbor", "0.25",
        "--edge-min-corr", "0.65",
        "--edge-base-min-corr", "0.75",
        "--expand-components",
        "--expand-min-support", "2",
        "--expand-min-inliers", "2",
        "--expand-max-hamming", "64",
        "--expand-min-geometry", "40",
        "--expand-min-neighbor", "0.25",
        "--expand-min-corr", "0.65",
        "--expand-max-residual", "4.5",
        "--jobs", str(jobs),
        "--chunksize", "8",
    ]


def compare_outputs(
    rust_dir: Path,
    python_dir: Path,
    report_path: Path,
    rust_runtime: float,
    python_runtime: float,
    comparison_command: list[str],
    rust_command: list[str],
    python_command: list[str],
) -> bool:
    rust = read_edges(rust_dir / "pairwise-matches.csv")
    python = read_edges(python_dir / "pairwise-matches.csv")
    all_keys = sorted(set(rust) | set(python))
    discrete_differences: list[str] = []
    numeric_violations: list[str] = []
    maxima = {field: 0.0 for field in NUMERIC_TOLERANCES}

    for key in all_keys:
        if key not in rust or key not in python:
            discrete_differences.append(f"{key}: missing from {'Rust' if key not in rust else 'Python'}")
            continue
        for field in DISCRETE_FIELDS:
            if rust[key][field] != python[key][field]:
                discrete_differences.append(
                    f"{key} {field}: rust={rust[key][field]} python={python[key][field]}"
                )
        for field, tolerance in NUMERIC_TOLERANCES.items():
            difference = abs(float(rust[key][field]) - float(python[key][field]))
            maxima[field] = max(maxima[field], difference)
            if difference > tolerance:
                numeric_violations.append(
                    f"{key} {field}: difference={difference:.6g} tolerance={tolerance:.6g}"
                )

    rust_patches = sorted((rust_dir / "patches").glob("*.raw"))
    patch_bytes_equal = all(
        path.read_bytes() == (python_dir / "patches" / path.name).read_bytes()
        for path in rust_patches
    )
    rust_visuals = sorted((rust_dir / "descriptors").glob("*.pgm"))
    python_visuals = sorted((python_dir / "descriptors").glob("*.pgm"))
    visual_names_equal = [path.name for path in rust_visuals] == [path.name for path in python_visuals]
    visual_bytes_equal = visual_names_equal and all(
        path.read_bytes() == (python_dir / "descriptors" / path.name).read_bytes()
        for path in rust_visuals
    )
    passed = (
        not discrete_differences
        and not numeric_violations
        and patch_bytes_equal
        and visual_bytes_equal
    )
    lines = [
        "Rust/Python mosaic comparison",
        "=============================",
        "",
        f"patch_bytes_equal: {'yes' if patch_bytes_equal else 'no'}",
        f"visualization_files: {len(rust_visuals)}/{len(python_visuals)}",
        f"visualization_bytes_equal: {'yes' if visual_bytes_equal else 'no'}",
        f"rust_edges: {len(rust)}",
        f"python_edges: {len(python)}",
        f"discrete_differences: {len(discrete_differences)}",
        f"numeric_violations: {len(numeric_violations)}",
        f"rust_wall_runtime_s: {rust_runtime:.3f}",
        f"python_wall_runtime_s: {python_runtime:.3f}",
        f"result: {'PASS' if passed else 'FAIL'}",
        "",
        f"command: {shlex.join(comparison_command)}",
        f"rust_command: {shlex.join(rust_command)}",
        f"python_command: {shlex.join(python_command)}",
        "",
        "maximum_numeric_differences:",
    ]
    lines.extend(f"- {field}: {maximum:.6g}" for field, maximum in maxima.items())
    if discrete_differences:
        lines.extend(["", "discrete_differences:", *[f"- {value}" for value in discrete_differences[:50]]])
    if numeric_violations:
        lines.extend(["", "numeric_violations:", *[f"- {value}" for value in numeric_violations[:50]]])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:11]))
    print(f"wrote {report_path}")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/finger-bio-mosaic-compare"))
    parser.add_argument("--patches", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--identity", default="")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    rust_dir = args.output_dir / "rust"
    python_dir = args.output_dir / "python"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common = common_arguments(args.patches, args.jobs)

    rust_command = [
        "cargo", "run", "--release", "-p", "finger-bio-cli", "--bin", "finger-bio", "--",
        "mosaic-sim", str(args.dataset), "--output-dir", str(rust_dir),
        "--seed", str(args.seed), *common,
    ]
    if args.identity:
        rust_command.extend(["--identity", args.identity])
    started = time.perf_counter()
    subprocess.run(rust_command, cwd=root, check=True)
    rust_runtime = time.perf_counter() - started

    python_command = [
        "python3", str(root / "tools" / "ft9201_patch_benchmark.py"),
        "mosaic-sim", str(args.dataset), "--output-dir", str(python_dir),
        "--patch-manifest", str(rust_dir / "patch-corpus.csv"),
        "--seed", str(args.seed), *common,
    ]
    started = time.perf_counter()
    subprocess.run(python_command, cwd=root, check=True)
    python_runtime = time.perf_counter() - started
    return 0 if compare_outputs(
        rust_dir,
        python_dir,
        args.output_dir / "comparison-report.txt",
        rust_runtime,
        python_runtime,
        ["python3", *sys.argv],
        rust_command,
        python_command,
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
