#!/usr/bin/env python3
"""Export Python pairwise matching results for Rust differential tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import ft9201_features as feat
import ft9201_preprocess as prep
import ft9201_patch_benchmark as benchmark


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=80)
    args = parser.parse_args()

    first_width, first_height, first_pixels = prep.load_image(
        args.first, args.width, args.height
    )
    second_width, second_height, second_pixels = prep.load_image(
        args.second, args.width, args.height
    )
    if (first_width, first_height) != (second_width, second_height):
        raise ValueError("input dimensions differ")

    first, _ = feat.extract_features(
        first_width, first_height, first_pixels, 64, 75.0, 0.18, 10, "random"
    )
    second, _ = feat.extract_features(
        second_width, second_height, second_pixels, 64, 75.0, 0.18, 10, "random"
    )
    matches = feat.match_features(first, second, 84, 0.85, True, 20.0, 0.8)
    angle, tx, ty, inliers = feat.ransac_similarity(first, second, matches, 8.0)
    residuals = feat.transform_residuals(first, second, inliers, angle, tx, ty)
    neighbor = feat.neighbor_consistency(first, second, inliers, angle, tx, ty)
    transform = benchmark.SimilarityTransform(angle, tx, ty)
    overlap = benchmark.patch_overlap_ratio(first_width, first_height, transform)
    first_gabor = prep.gabor_bank(first_width, first_height, first_pixels)
    second_gabor = prep.gabor_bank(second_width, second_height, second_pixels)
    ncc, ncc_pixels = benchmark.image_overlap_ncc(
        first_width, first_height, first_gabor, second_gabor, transform, 2
    )
    average_hamming = (
        sum(feat.hamming_hex(first[i].descriptor, second[j].descriptor) for i, j, _ in inliers)
        / len(inliers)
        if inliers
        else 9999.0
    )
    geometry = benchmark.edge_geometry_score(
        len(inliers),
        average_hamming,
        (sum(value * value for value in residuals) / len(residuals)) ** 0.5
        if residuals
        else 9999.0,
        8.0,
        overlap,
        neighbor[0],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "matches.tsv").write_text(
        "".join(f"{i}\t{j}\t{repr(distance)}\n" for i, j, distance in matches),
        encoding="utf-8",
    )
    inlier_set = {(i, j, distance) for i, j, distance in inliers}
    (args.output_dir / "inliers.tsv").write_text(
        "".join(
            f"{i}\t{j}\t{repr(distance)}\t{repr(residual)}\n"
            for (i, j, distance), residual in zip(inliers, residuals)
            if (i, j, distance) in inlier_set
        ),
        encoding="utf-8",
    )
    (args.output_dir / "result.txt").write_text(
        "\n".join(
            [
                f"angle={repr(angle)}",
                f"tx={repr(tx)}",
                f"ty={repr(ty)}",
                f"neighbor_ratio={repr(neighbor[0])}",
                f"neighbor_hits={neighbor[1]}",
                f"neighbor_total={neighbor[2]}",
                f"overlap_ratio={repr(overlap)}",
                f"overlap_ncc={repr(ncc)}",
                f"overlap_pixels={ncc_pixels}",
                f"average_hamming={repr(average_hamming)}",
                f"geometry_score={repr(geometry)}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
