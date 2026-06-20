#!/usr/bin/env python3
"""Export Python preprocessing intermediates for Rust differential tests."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import ft9201_preprocess as prep
import ft9201_features as feature_reference


def write_f64le(path: Path, values: list[float]) -> None:
    with path.open("wb") as output:
        for value in values:
            output.write(struct.pack("<d", value))


def write_features(path: Path, features: list[feature_reference.Feature]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for feature in features:
            spectral = ",".join(repr(value) for value in feature.spectral)
            output.write(
                "\t".join(
                    [
                        str(feature.x),
                        str(feature.y),
                        repr(feature.angle),
                        repr(feature.response),
                        repr(feature.coherence),
                        feature.descriptor,
                        str(feature.descriptor_ones),
                        repr(feature.descriptor_balance),
                        repr(feature.patch_std),
                        spectral,
                    ]
                )
                + "\n"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=80)
    args = parser.parse_args()

    width, height, pixels = prep.load_image(args.input, args.width, args.height)
    standardized = prep.local_standardize(width, height, pixels)
    gradient_x, gradient_y = prep.sobel_gradients(width, height, standardized)
    orientations, coherence = prep.orientation_and_coherence(width, height, standardized)
    orientation_gray = prep.orientation_to_gray(orientations)
    coherence_gray = prep.coherence_to_gray(coherence)
    gabor = prep.gabor_bank(width, height, pixels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "input.raw").write_bytes(bytes(pixels))
    (args.output_dir / "standardized.raw").write_bytes(bytes(standardized))
    (args.output_dir / "orientation-gray.raw").write_bytes(bytes(orientation_gray))
    (args.output_dir / "coherence-gray.raw").write_bytes(bytes(coherence_gray))
    (args.output_dir / "gabor.raw").write_bytes(bytes(gabor))
    write_f64le(args.output_dir / "sobel-x.f64le", gradient_x)
    write_f64le(args.output_dir / "sobel-y.f64le", gradient_y)
    write_f64le(args.output_dir / "orientation.f64le", orientations)
    write_f64le(args.output_dir / "coherence.f64le", coherence)
    for descriptor_mode in ("random", "context", "hybrid", "profile"):
        features, _feature_maps = feature_reference.extract_features(
            width,
            height,
            pixels,
            max_features=64,
            min_response_pct=75.0,
            min_coherence=0.18,
            border=10,
            descriptor_mode=descriptor_mode,
        )
        write_features(
            args.output_dir / f"features-{descriptor_mode}.tsv", features
        )
    (args.output_dir / "manifest.txt").write_text(
        "\n".join(
            [
                "schema_version=1",
                f"source={args.input}",
                f"width={width}",
                f"height={height}",
                "standardize_radius=7",
                "standardize_target_stddev=48.0",
                "orientation_radius=5",
                "gabor_orientations=8",
                "gabor_wavelength=8.0",
                "gabor_sigma=3.2",
                "gabor_gamma=0.55",
                "gabor_response_scale=3.0",
                "float_encoding=f64le",
                "feature_max_count=64",
                "feature_response_percentile=75.0",
                "feature_min_coherence=0.18",
                "feature_border=10",
                "feature_nonmax_radius=4",
                "feature_descriptor_modes=random,context,hybrid,profile",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
