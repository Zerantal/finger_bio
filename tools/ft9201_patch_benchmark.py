#!/usr/bin/env python3
"""Build and evaluate controlled fingerprint patch benchmarks."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import multiprocessing
import random
import shlex
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import ft9201_features as feat
import ft9201_preprocess as prep

WIDTH = 64
HEIGHT = 80
IMAGE_EXTS = {".tif", ".tiff", ".bmp", ".png", ".pgm"}

_ROTATION_GALLERY: list["GalleryPatch"] = []
_ROTATION_ARGS: argparse.Namespace | None = None
_ROTATION_OUTPUT_DIR: Path | None = None
_ROTATION_IMAGE_CACHE: dict[Path, tuple[int, int, list[int]]] = {}
_MOSAIC_PATCHES: list["MosaicPatch"] = []
_MOSAIC_ARGS: argparse.Namespace | None = None


def write_program_arguments(fp) -> None:
    fp.write(f"\ncommand: {shlex.join(sys.argv)}\n")
    fp.write("program_arguments:\n")
    for argument in sys.argv[1:]:
        fp.write(f"- {shlex.quote(argument)}\n")


@dataclass
class SourceImage:
    path: Path
    dataset: str
    identity: str
    impression: str


@dataclass
class Scenario:
    name: str
    rotation_deg: float
    dx: float
    dy: float
    contrast: float = 1.0
    brightness: float = 0.0
    noise: float = 0.0


@dataclass
class GalleryPatch:
    name: str
    identity: str
    source: SourceImage
    center_x: float
    center_y: float
    pixels: list[int]
    features: list[feat.Feature]


@dataclass
class RotationTrial:
    trial: int
    gallery_index: int
    rotation_deg: float
    dx: float
    dy: float
    seed: int


@dataclass
class MosaicPairTask:
    a: int
    b: int


@dataclass
class MosaicPatch:
    index: int
    name: str
    identity: str
    source: SourceImage
    center_x: float
    center_y: float
    rotation_deg: float
    pixels: list[int]
    enhanced_pixels: list[int]
    features: list[feat.Feature]


@dataclass
class SimilarityTransform:
    angle: float
    tx: float
    ty: float


@dataclass
class MosaicEdge:
    a: int
    b: int
    transform_ab: SimilarityTransform
    inliers: int
    avg_hamming: float
    avg_spectral: float
    residual_rms: float
    inlier_spread: float
    overlap_ratio: float
    overlap_ncc: float
    overlap_corr: float
    overlap_pixels: int
    neighbor_consistency: float
    neighbor_hits: int
    neighbor_total: int
    geometry_score: float
    score: float
    accepted: bool
    base_accepted: bool
    provisional: bool = False
    cycle_confirmed: bool = False
    expanded: bool = False


def parse_scenario(spec: str) -> Scenario:
    parts = spec.split(":")
    if len(parts) < 4:
        raise ValueError(f"scenario must be name:rotation_deg:dx:dy[:contrast[:brightness[:noise]]]: {spec}")
    return Scenario(
        name=parts[0],
        rotation_deg=float(parts[1]),
        dx=float(parts[2]),
        dy=float(parts[3]),
        contrast=float(parts[4]) if len(parts) > 4 else 1.0,
        brightness=float(parts[5]) if len(parts) > 5 else 0.0,
        noise=float(parts[6]) if len(parts) > 6 else 0.0,
    )


def default_scenarios() -> list[Scenario]:
    return [
        Scenario("same", 0.0, 0.0, 0.0),
        Scenario("rot_p5", 5.0, 0.0, 0.0),
        Scenario("rot_m5", -5.0, 0.0, 0.0),
        Scenario("rot_p10", 10.0, 0.0, 0.0),
        Scenario("rot_p20", 20.0, 0.0, 0.0),
        Scenario("dx8", 0.0, 8.0, 0.0),
        Scenario("dy8", 0.0, 0.0, 8.0),
        Scenario("rot_p10_dx6", 10.0, 6.0, 0.0),
        Scenario("low_contrast", 0.0, 0.0, 0.0, contrast=0.65),
        Scenario("noise8", 0.0, 0.0, 0.0, noise=8.0),
    ]


def identity_from_path(dataset: str, path: Path) -> tuple[str, str]:
    stem = path.stem
    parts = stem.split("_")
    if len(parts) == 2:
        # FVC style: finger_impression.
        return f"{dataset}:{parts[0]}", parts[1]
    if len(parts) >= 3:
        # Neurotechnology style: subject_finger_impression.
        return f"{dataset}:{parts[0]}_{parts[1]}", parts[2]
    return f"{dataset}:{stem}", "1"


def discover_sources(roots: list[Path]) -> list[SourceImage]:
    sources = []
    for root in roots:
        dataset = root.name
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                identity, impression = identity_from_path(dataset, path)
                sources.append(SourceImage(path, dataset, identity, impression))
    return sources


def load_source_image(path: Path) -> tuple[int, int, list[int]]:
    if path.suffix.lower() == ".pgm":
        return prep.load_pgm(path.read_bytes(), path)

    proc = subprocess.run(
        [
            "magick",
            str(path),
            "-colorspace",
            "Gray",
            "-depth",
            "8",
            "pgm:-",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    return prep.load_pgm(proc.stdout, path)


def sample_bilinear(width: int, height: int, pixels: list[int], x: float, y: float) -> float:
    if x < 0 or y < 0 or x > width - 1 or y > height - 1:
        return 128.0
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(width - 1, x0 + 1)
    y1 = min(height - 1, y0 + 1)
    fx = x - x0
    fy = y - y0
    p00 = pixels[y0 * width + x0]
    p10 = pixels[y0 * width + x1]
    p01 = pixels[y1 * width + x0]
    p11 = pixels[y1 * width + x1]
    top = p00 * (1.0 - fx) + p10 * fx
    bot = p01 * (1.0 - fx) + p11 * fx
    return top * (1.0 - fy) + bot * fy


def patch_from_image(
    patch_width: int,
    patch_height: int,
    width: int,
    height: int,
    pixels: list[int],
    cx: float,
    cy: float,
    scenario: Scenario,
    rng: random.Random,
) -> list[int]:
    angle = math.radians(scenario.rotation_deg)
    ca = math.cos(angle)
    sa = math.sin(angle)
    out = []
    for y in range(patch_height):
        py = y - (patch_height - 1) / 2.0
        for x in range(patch_width):
            px = x - (patch_width - 1) / 2.0
            sx = cx + scenario.dx + px * ca - py * sa
            sy = cy + scenario.dy + px * sa + py * ca
            value = sample_bilinear(width, height, pixels, sx, sy)
            value = 128.0 + (value - 128.0) * scenario.contrast + scenario.brightness
            if scenario.noise > 0:
                value += rng.gauss(0.0, scenario.noise)
            out.append(prep.clamp(value))
    return out


def patch_from_patch(
    patch_width: int,
    patch_height: int,
    pixels: list[int],
    scenario: Scenario,
    rng: random.Random,
) -> list[int]:
    angle = math.radians(scenario.rotation_deg)
    ca = math.cos(angle)
    sa = math.sin(angle)
    cx = (patch_width - 1) / 2.0
    cy = (patch_height - 1) / 2.0
    out = []
    for y in range(patch_height):
        py = y - cy
        for x in range(patch_width):
            px = x - cx
            sx = cx + scenario.dx + px * ca - py * sa
            sy = cy + scenario.dy + px * sa + py * ca
            value = sample_bilinear(patch_width, patch_height, pixels, sx, sy)
            value = 128.0 + (value - 128.0) * scenario.contrast + scenario.brightness
            if scenario.noise > 0:
                value += rng.gauss(0.0, scenario.noise)
            out.append(prep.clamp(value))
    return out


def valid_center(width: int, height: int, margin: int, rng: random.Random) -> tuple[float, float]:
    if width <= margin * 2 or height <= margin * 2:
        raise ValueError(f"source image {width}x{height} is too small for margin {margin}")
    return (
        rng.uniform(margin, width - margin),
        rng.uniform(margin, height - margin),
    )


def transform_point_xy(transform: SimilarityTransform, x: float, y: float) -> tuple[float, float]:
    ca = math.cos(transform.angle)
    sa = math.sin(transform.angle)
    return x * ca - y * sa + transform.tx, x * sa + y * ca + transform.ty


def invert_transform(transform: SimilarityTransform) -> SimilarityTransform:
    angle = -transform.angle
    ca = math.cos(angle)
    sa = math.sin(angle)
    tx = -(transform.tx * ca - transform.ty * sa)
    ty = -(transform.tx * sa + transform.ty * ca)
    return SimilarityTransform(angle, tx, ty)


def compose_transform(a: SimilarityTransform, b: SimilarityTransform) -> SimilarityTransform:
    # Return transform equivalent to a(b(point)).
    tx, ty = transform_point_xy(a, b.tx, b.ty)
    return SimilarityTransform(a.angle + b.angle, tx, ty)


def patch_to_source_transform(
    patch_width: int,
    patch_height: int,
    center_x: float,
    center_y: float,
    rotation_deg: float,
) -> SimilarityTransform:
    angle = math.radians(rotation_deg)
    ca = math.cos(angle)
    sa = math.sin(angle)
    hx = (patch_width - 1) / 2.0
    hy = (patch_height - 1) / 2.0
    tx = center_x - (hx * ca - hy * sa)
    ty = center_y - (hx * sa + hy * ca)
    return SimilarityTransform(angle, tx, ty)


def transform_angle_error_deg(a: SimilarityTransform, b: SimilarityTransform) -> float:
    return abs(math.degrees(feat.angle_diff(a.angle, b.angle)))


def transform_translation_error(a: SimilarityTransform, b: SimilarityTransform) -> float:
    return math.hypot(a.tx - b.tx, a.ty - b.ty)


def render_pose_mosaic(
    patches: list[MosaicPatch],
    poses: dict[int, SimilarityTransform],
    patch_width: int,
    patch_height: int,
) -> tuple[int, int, list[int], dict[int, tuple[float, float]]]:
    corners: list[tuple[float, float]] = []
    for patch in patches:
        pose = poses.get(patch.index)
        if pose is None:
            continue
        for x, y in ((0, 0), (patch_width - 1, 0), (0, patch_height - 1), (patch_width - 1, patch_height - 1)):
            corners.append(transform_point_xy(pose, x, y))

    if not corners:
        return patch_width, patch_height, [128] * (patch_width * patch_height), {}

    min_x = math.floor(min(x for x, _ in corners))
    min_y = math.floor(min(y for _, y in corners))
    max_x = math.ceil(max(x for x, _ in corners))
    max_y = math.ceil(max(y for _, y in corners))
    out_width = max(1, int(max_x - min_x + 1))
    out_height = max(1, int(max_y - min_y + 1))
    sums = [0.0] * (out_width * out_height)
    counts = [0] * (out_width * out_height)
    offsets: dict[int, tuple[float, float]] = {}

    for patch in patches:
        pose = poses.get(patch.index)
        if pose is None:
            continue
        ox, oy = transform_point_xy(pose, 0.0, 0.0)
        offsets[patch.index] = (ox - min_x, oy - min_y)
        for y in range(patch_height):
            for x in range(patch_width):
                gx, gy = transform_point_xy(pose, x, y)
                fx = gx - min_x
                fy = gy - min_y
                ix = int(math.floor(fx))
                iy = int(math.floor(fy))
                wx = fx - ix
                wy = fy - iy
                value = patch.pixels[y * patch_width + x]
                for dx, x_weight in ((0, 1.0 - wx), (1, wx)):
                    for dy, y_weight in ((0, 1.0 - wy), (1, wy)):
                        oxi = ix + dx
                        oyi = iy + dy
                        if 0 <= oxi < out_width and 0 <= oyi < out_height:
                            weight = x_weight * y_weight
                            pos = oyi * out_width + oxi
                            sums[pos] += value * weight
                            counts[pos] += weight

    out = [
        prep.clamp(sums[i] / counts[i]) if counts[i] else 128
        for i in range(out_width * out_height)
    ]
    return out_width, out_height, out, offsets


def descriptor_bits_pixels(descriptor: str, side: int = 16) -> list[int]:
    bits = []
    for char in descriptor:
        value = int(char, 16)
        bits.extend(255 if value & (1 << bit) else 0 for bit in (3, 2, 1, 0))
    total = side * side
    if len(bits) < total:
        bits.extend([128] * (total - len(bits)))
    return bits[:total]


def paste_tile(
    out: list[int],
    out_width: int,
    tile_width: int,
    tile_height: int,
    tile: list[int],
    ox: int,
    oy: int,
) -> None:
    for y in range(tile_height):
        row = (oy + y) * out_width
        tile_row = y * tile_width
        for x in range(tile_width):
            out[row + ox + x] = tile[tile_row + x]


def scale_grid(values: list[float], width: int, height: int, scale: int = 4) -> tuple[int, int, list[int]]:
    lo = min(values) if values else 0.0
    hi = max(values) if values else 1.0
    span = hi - lo if hi > lo else 1.0
    out_width = width * scale
    out_height = height * scale
    out = [128] * (out_width * out_height)
    for y in range(height):
        for x in range(width):
            value = prep.clamp((values[y * width + x] - lo) * 255.0 / span)
            for yy in range(scale):
                row = (y * scale + yy) * out_width
                for xx in range(scale):
                    out[row + x * scale + xx] = value
    return out_width, out_height, out


def spectral_tile(feature: feat.Feature, coeffs: int = 5, scale: int = 4) -> tuple[int, int, list[int]]:
    grid = [0.0] * (coeffs * coeffs)
    spectral = list(feature.spectral)
    index = 0
    for y in range(coeffs):
        for x in range(coeffs):
            if x == 0 and y == 0:
                grid[y * coeffs + x] = 0.0
            elif index < len(spectral):
                grid[y * coeffs + x] = spectral[index]
                index += 1
    return scale_grid(grid, coeffs, coeffs, scale)


def write_feature_contact_sheets(
    patch: MosaicPatch,
    output_dir: Path,
    patch_width: int,
    patch_height: int,
    max_tiles: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay = feat.draw_features(patch_width, patch_height, patch.pixels, patch.features)
    prep.write_pgm(output_dir / f"{patch.name}-features.pgm", patch_width, patch_height, overlay)

    features = patch.features[:max_tiles]
    if not features:
        return

    columns = min(8, max(1, len(features)))
    rows = math.ceil(len(features) / columns)
    gap = 2

    bit_side = 16
    bit_width = columns * bit_side + (columns - 1) * gap
    bit_height = rows * bit_side + (rows - 1) * gap
    bit_sheet = [128] * (bit_width * bit_height)

    spectral_width, spectral_height, _ = spectral_tile(features[0])
    spec_sheet_width = columns * spectral_width + (columns - 1) * gap
    spec_sheet_height = rows * spectral_height + (rows - 1) * gap
    spec_sheet = [128] * (spec_sheet_width * spec_sheet_height)

    for index, feature in enumerate(features):
        col = index % columns
        row = index // columns
        bit_tile = descriptor_bits_pixels(feature.descriptor, bit_side)
        paste_tile(
            bit_sheet,
            bit_width,
            bit_side,
            bit_side,
            bit_tile,
            col * (bit_side + gap),
            row * (bit_side + gap),
        )
        sw, sh, spec_tile = spectral_tile(feature)
        paste_tile(
            spec_sheet,
            spec_sheet_width,
            sw,
            sh,
            spec_tile,
            col * (sw + gap),
            row * (sh + gap),
        )

    prep.write_pgm(output_dir / f"{patch.name}-descriptor-bits.pgm", bit_width, bit_height, bit_sheet)
    prep.write_pgm(output_dir / f"{patch.name}-spectral.pgm", spec_sheet_width, spec_sheet_height, spec_sheet)


def patch_overlap_ratio(
    width: int,
    height: int,
    transform: SimilarityTransform,
    step: int = 4,
) -> float:
    total = 0
    inside = 0
    for y in range(0, height, step):
        for x in range(0, width, step):
            total += 1
            gx, gy = transform_point_xy(transform, x + 0.5, y + 0.5)
            if 0.0 <= gx < width and 0.0 <= gy < height:
                inside += 1
    return inside / total if total else 0.0


def image_overlap_ncc(
    width: int,
    height: int,
    a_pixels: list[int],
    b_pixels: list[int],
    transform: SimilarityTransform,
    step: int = 2,
) -> tuple[float, int]:
    step = max(1, step)
    a_vals: list[float] = []
    b_vals: list[float] = []
    for y in range(0, height, step):
        for x in range(0, width, step):
            bx, by = transform_point_xy(transform, x + 0.5, y + 0.5)
            if bx < 0.0 or by < 0.0 or bx > width - 1 or by > height - 1:
                continue
            a_vals.append(float(a_pixels[y * width + x]))
            b_vals.append(sample_bilinear(width, height, b_pixels, bx, by))

    count = len(a_vals)
    if count < 2:
        return 0.0, count

    mean_a = sum(a_vals) / count
    mean_b = sum(b_vals) / count
    var_a = 0.0
    var_b = 0.0
    cov = 0.0
    for av, bv in zip(a_vals, b_vals):
        da = av - mean_a
        db = bv - mean_b
        var_a += da * da
        var_b += db * db
        cov += da * db

    denom = math.sqrt(var_a * var_b)
    if denom <= 1.0e-9:
        return 0.0, count
    return cov / denom, count


def edge_geometry_score(
    inliers: int,
    avg_hamming: float,
    residual_rms: float,
    ransac_error: float,
    overlap: float,
    neighbor_ratio: float,
) -> float:
    inlier_term = feat.clamp01(inliers / 6.0)
    hamming_term = feat.clamp01(1.0 - avg_hamming / 48.0) if inliers else 0.0
    residual_term = feat.clamp01(1.0 - residual_rms / max(ransac_error, 1.0)) if inliers else 0.0
    return 100.0 * (
        0.25 * inlier_term
        + 0.20 * hamming_term
        + 0.20 * residual_term
        + 0.20 * overlap
        + 0.15 * neighbor_ratio
    )


def group_by_identity(sources: list[SourceImage]) -> dict[str, list[SourceImage]]:
    grouped: dict[str, list[SourceImage]] = {}
    for source in sources:
        grouped.setdefault(source.identity, []).append(source)
    return grouped


def choose_identities(grouped: dict[str, list[SourceImage]], count: int, rng: random.Random) -> list[str]:
    eligible = [identity for identity, images in grouped.items() if images]
    eligible.sort()
    rng.shuffle(eligible)
    return eligible[:count] if count > 0 else eligible


def write_manifest_header(path: Path) -> csv.DictWriter:
    fp = path.open("w", newline="", encoding="utf-8")
    fieldnames = [
        "pair_id",
        "label",
        "scenario",
        "identity",
        "other_identity",
        "enroll_patch",
        "probe_patch",
        "source_image",
        "probe_source_image",
        "patch_width",
        "patch_height",
        "center_x",
        "center_y",
        "rotation_deg",
        "dx",
        "dy",
        "contrast",
        "brightness",
        "noise",
    ]
    writer = csv.DictWriter(fp, fieldnames=fieldnames)
    writer.writeheader()
    writer._ft9201_fp = fp  # type: ignore[attr-defined]
    return writer


def close_manifest(writer: csv.DictWriter) -> None:
    fp = getattr(writer, "_ft9201_fp")
    fp.close()


def command_build(args: argparse.Namespace) -> int:
    if not validate_patch_size(args):
        return 1

    rng = random.Random(args.seed)
    scenarios = [parse_scenario(spec) for spec in args.scenario] if args.scenario else default_scenarios()
    sources = discover_sources(args.inputs)
    grouped = group_by_identity(sources)
    identities = choose_identities(grouped, args.identities, rng)
    if len(identities) < 2:
        print("need at least two identities")
        return 1

    margin = int(math.ceil(math.hypot(args.patch_width, args.patch_height) / 2.0 + args.max_translation + 4))
    patches_dir = args.output_dir / "patches"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)
    manifest = write_manifest_header(args.output_dir / "pairs.csv")
    pair_id = 1

    image_cache: dict[Path, tuple[int, int, list[int]]] = {}

    def load_cached(path: Path) -> tuple[int, int, list[int]]:
        if path not in image_cache:
            image_cache[path] = load_source_image(path)
        return image_cache[path]

    for identity_index, identity in enumerate(identities):
        images = sorted(grouped[identity], key=lambda s: (s.impression, s.path.name))
        other_identity = identities[(identity_index + 1) % len(identities)]
        other_images = sorted(grouped[other_identity], key=lambda s: (s.impression, s.path.name))
        source = images[0]
        other_source = other_images[0]
        width, height, pixels = load_cached(source.path)
        other_width, other_height, other_pixels = load_cached(other_source.path)

        for patch_index in range(1, args.patches_per_identity + 1):
            cx, cy = valid_center(width, height, margin, rng)
            ocx, ocy = valid_center(other_width, other_height, margin, rng)
            enroll_name = f"{identity.replace(':', '_')}_p{patch_index:03d}_enroll"
            enroll_rel = Path("patches") / f"{enroll_name}.raw"
            enroll_pixels = patch_from_image(args.patch_width, args.patch_height, width, height, pixels, cx, cy, Scenario("enroll", 0, 0, 0), rng)
            (args.output_dir / enroll_rel).write_bytes(bytes(enroll_pixels))
            prep.write_pgm(args.output_dir / "patches" / f"{enroll_name}.pgm", args.patch_width, args.patch_height, enroll_pixels)

            for scenario in scenarios:
                probe_name = f"{identity.replace(':', '_')}_p{patch_index:03d}_{scenario.name}"
                probe_rel = Path("patches") / f"{probe_name}.raw"
                probe_pixels = patch_from_image(args.patch_width, args.patch_height, width, height, pixels, cx, cy, scenario, rng)
                (args.output_dir / probe_rel).write_bytes(bytes(probe_pixels))
                prep.write_pgm(args.output_dir / "patches" / f"{probe_name}.pgm", args.patch_width, args.patch_height, probe_pixels)

                manifest.writerow({
                    "pair_id": f"same-{pair_id:06d}",
                    "label": "same",
                    "scenario": scenario.name,
                    "identity": identity,
                    "other_identity": "",
                    "enroll_patch": enroll_rel.as_posix(),
                    "probe_patch": probe_rel.as_posix(),
                    "source_image": str(source.path),
                    "probe_source_image": str(source.path),
                    "patch_width": str(args.patch_width),
                    "patch_height": str(args.patch_height),
                    "center_x": f"{cx:.2f}",
                    "center_y": f"{cy:.2f}",
                    "rotation_deg": f"{scenario.rotation_deg:.2f}",
                    "dx": f"{scenario.dx:.2f}",
                    "dy": f"{scenario.dy:.2f}",
                    "contrast": f"{scenario.contrast:.3f}",
                    "brightness": f"{scenario.brightness:.2f}",
                    "noise": f"{scenario.noise:.2f}",
                })
                pair_id += 1

                wrong_name = f"{other_identity.replace(':', '_')}_p{patch_index:03d}_{scenario.name}_wrong_for_{identity.replace(':', '_')}"
                wrong_rel = Path("patches") / f"{wrong_name}.raw"
                wrong_pixels = patch_from_image(args.patch_width, args.patch_height, other_width, other_height, other_pixels, ocx, ocy, scenario, rng)
                (args.output_dir / wrong_rel).write_bytes(bytes(wrong_pixels))
                prep.write_pgm(args.output_dir / "patches" / f"{wrong_name}.pgm", args.patch_width, args.patch_height, wrong_pixels)
                manifest.writerow({
                    "pair_id": f"wrong-{pair_id:06d}",
                    "label": "wrong",
                    "scenario": scenario.name,
                    "identity": identity,
                    "other_identity": other_identity,
                    "enroll_patch": enroll_rel.as_posix(),
                    "probe_patch": wrong_rel.as_posix(),
                    "source_image": str(source.path),
                    "probe_source_image": str(other_source.path),
                    "patch_width": str(args.patch_width),
                    "patch_height": str(args.patch_height),
                    "center_x": f"{cx:.2f}",
                    "center_y": f"{cy:.2f}",
                    "rotation_deg": f"{scenario.rotation_deg:.2f}",
                    "dx": f"{scenario.dx:.2f}",
                    "dy": f"{scenario.dy:.2f}",
                    "contrast": f"{scenario.contrast:.3f}",
                    "brightness": f"{scenario.brightness:.2f}",
                    "noise": f"{scenario.noise:.2f}",
                })
                pair_id += 1

    close_manifest(manifest)
    write_build_report(args.output_dir, identities, scenarios, pair_id - 1, args.patch_width, args.patch_height)
    print(f"benchmark built: {args.output_dir}")
    print(f"pairs: {pair_id - 1}")
    return 0


def write_build_report(
    output_dir: Path,
    identities: list[str],
    scenarios: list[Scenario],
    pair_count: int,
    patch_width: int,
    patch_height: int,
) -> None:
    with (output_dir / "benchmark-report.txt").open("w", encoding="utf-8") as fp:
        fp.write("FT9201 patch benchmark\n")
        fp.write("======================\n\n")
        fp.write(f"identities: {len(identities)}\n")
        fp.write(f"patch_size: {patch_width}x{patch_height}\n")
        fp.write(f"scenarios: {len(scenarios)}\n")
        fp.write(f"pairs: {pair_count}\n\n")
        fp.write("scenario_list:\n")
        for scenario in scenarios:
            fp.write(
                f"- {scenario.name}: rotation={scenario.rotation_deg:.2f} "
                f"dx={scenario.dx:.2f} dy={scenario.dy:.2f} "
                f"contrast={scenario.contrast:.3f} brightness={scenario.brightness:.2f} "
                f"noise={scenario.noise:.2f}\n"
            )


def extract_patch_features(
    patch_path: Path,
    cache: dict[tuple[Path, int, int], list[feat.Feature]],
    output_dir: Path,
    args: argparse.Namespace,
    patch_width: int,
    patch_height: int,
) -> list[feat.Feature]:
    cache_key = (patch_path, patch_width, patch_height)
    if cache_key not in cache:
        frame = feat.write_feature_outputs(
            patch_path,
            output_dir / "features",
            patch_width,
            patch_height,
            args.max_features,
            args.min_response_pct,
            args.min_coherence,
            args.border,
            args.descriptor_mode,
        )
        cache[cache_key] = frame.features
    return cache[cache_key]


def extract_pixels_features(
    pixels: list[int],
    args: argparse.Namespace,
) -> list[feat.Feature]:
    features, _ = feat.extract_features(
        args.patch_width,
        args.patch_height,
        pixels,
        args.max_features,
        args.min_response_pct,
        args.min_coherence,
        args.border,
        args.descriptor_mode,
        args.foreground_mask,
        args.foreground_radius,
        args.foreground_low_stddev,
        args.foreground_high_stddev,
        args.foreground_smooth_radius,
        args.min_foreground_center,
        args.min_foreground_support,
    )
    return features


def manifest_patch_size(pair: dict[str, str], args: argparse.Namespace) -> tuple[int, int]:
    width = int(pair.get("patch_width") or args.patch_width)
    height = int(pair.get("patch_height") or args.patch_height)
    return width, height


def feature_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--descriptor-mode", choices=["random", "context", "hybrid", "profile"], default="random")
    parser.add_argument("--max-features", type=int, default=32)
    parser.add_argument("--min-response-pct", type=float, default=75.0)
    parser.add_argument("--min-coherence", type=float, default=0.18)
    parser.add_argument("--border", type=int, default=10)
    parser.add_argument("--foreground-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--foreground-radius", type=int, default=7)
    parser.add_argument("--foreground-low-stddev", type=float, default=5.0)
    parser.add_argument("--foreground-high-stddev", type=float, default=12.0)
    parser.add_argument("--foreground-smooth-radius", type=int, default=2)
    parser.add_argument("--min-foreground-center", type=float, default=0.15)
    parser.add_argument("--min-foreground-support", type=float, default=0.25)
    parser.add_argument("--max-distance", type=int, default=84)
    parser.add_argument("--ratio", type=float, default=0.85)
    parser.add_argument("--mutual", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ransac-error", type=float, default=8.0)
    parser.add_argument("--accept-rule", choices=["composite", "simple", "strict"], default="composite")
    parser.add_argument("--accept-min-inliers", type=int, default=3)
    parser.add_argument("--accept-max-hamming", type=float, default=32.0)
    parser.add_argument("--accept-mid-hamming", type=float, default=16.0)
    parser.add_argument("--accept-low-hamming", type=float, default=12.0)
    parser.add_argument("--accept-strict-inliers", type=int, default=5)
    parser.add_argument("--spectral-weight", type=float, default=0.0)
    parser.add_argument("--spectral-max-distance", type=float, default=9999.0)


def patch_size_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patch-width", type=int, default=WIDTH)
    parser.add_argument("--patch-height", type=int, default=HEIGHT)


def validate_patch_size(args: argparse.Namespace) -> bool:
    if args.patch_width <= 0 or args.patch_height <= 0:
        print("--patch-width and --patch-height must be greater than zero")
        return False
    return True


def match_probe_to_gallery(
    probe_name: str,
    probe_features: list[feat.Feature],
    gallery: list[GalleryPatch],
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    rows = []
    for patch in gallery:
        row = feat.match_row(
            probe_name,
            patch.name,
            probe_features,
            patch.features,
            None,
            args.max_distance,
            args.ratio,
            args.mutual,
            args.ransac_error,
            args.accept_rule,
            args.accept_min_inliers,
            args.accept_max_hamming,
            args.accept_mid_hamming,
            args.accept_low_hamming,
            args.accept_strict_inliers,
            False,
            9999,
            0.0,
            args.spectral_weight,
            args.spectral_max_distance,
        )
        row["gallery_identity"] = patch.identity
        rows.append(row)
    return sorted(rows, key=feat.match_row_sort_key, reverse=True)


def command_eval(args: argparse.Namespace) -> int:
    if not validate_patch_size(args):
        return 1

    manifest_path = args.benchmark_dir / "pairs.csv"
    if not manifest_path.exists():
        print(f"missing {manifest_path}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_cache: dict[tuple[Path, int, int], list[feat.Feature]] = {}
    rows = []
    with manifest_path.open("r", newline="", encoding="utf-8") as fp:
        for idx, pair in enumerate(csv.DictReader(fp), start=1):
            if args.limit_pairs and idx > args.limit_pairs:
                break
            enroll_path = args.benchmark_dir / pair["enroll_patch"]
            probe_path = args.benchmark_dir / pair["probe_patch"]
            patch_width, patch_height = manifest_patch_size(pair, args)
            enroll_features = extract_patch_features(
                enroll_path,
                feature_cache,
                args.output_dir,
                args,
                patch_width,
                patch_height,
            )
            probe_features = extract_patch_features(
                probe_path,
                feature_cache,
                args.output_dir,
                args,
                patch_width,
                patch_height,
            )
            row = feat.match_row(
                pair["probe_patch"],
                pair["enroll_patch"],
                probe_features,
                enroll_features,
                None,
                args.max_distance,
                args.ratio,
                args.mutual,
                args.ransac_error,
                args.accept_rule,
                args.accept_min_inliers,
                args.accept_max_hamming,
                args.accept_mid_hamming,
                args.accept_low_hamming,
                args.accept_strict_inliers,
                False,
                9999,
                0.0,
                args.spectral_weight,
                args.spectral_max_distance,
            )
            row.update({
                "pair_id": pair["pair_id"],
                "label": pair["label"],
                "scenario": pair["scenario"],
                "identity": pair["identity"],
                "other_identity": pair["other_identity"],
                "patch_width": str(patch_width),
                "patch_height": str(patch_height),
                "rotation_deg": pair["rotation_deg"],
                "dx": pair["dx"],
                "dy": pair["dy"],
                "contrast": pair["contrast"],
                "brightness": pair["brightness"],
                "noise": pair["noise"],
            })
            rows.append(row)

    results_csv = args.output_dir / "pair-results.csv"
    fieldnames = [
        "pair_id",
        "label",
        "scenario",
        "identity",
        "other_identity",
        "patch_width",
        "patch_height",
        "rotation_deg",
        "dx",
        "dy",
        "contrast",
        "brightness",
        "noise",
        "probe",
        "gallery",
        "probe_features",
        "gallery_features",
        "gallery_features_used",
        "matches",
        "avg_hamming",
        "ransac_inliers",
        "avg_inlier_hamming",
        "avg_inlier_spectral",
        "weighted_inliers",
        "avg_inlier_weight",
        "generic_inliers",
        "residual_rms",
        "residual_max",
        "overlap_ratio",
        "neighbor_consistency",
        "neighbor_hits",
        "neighbor_total",
        "geometry_score",
        "angle_deg",
        "tx",
        "ty",
        "accepted",
        "accept_rule",
        "score",
    ]
    with results_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_eval_report(args.output_dir / "eval-report.txt", rows)
    print(f"benchmark evaluated: {args.output_dir}")
    print(f"pairs: {len(rows)}")
    print(f"wrote {results_csv}")
    return 0


def write_eval_report(path: Path, rows: list[dict[str, str]]) -> None:
    total_same = sum(1 for row in rows if row["label"] == "same")
    total_wrong = sum(1 for row in rows if row["label"] == "wrong")
    accept_same = sum(1 for row in rows if row["label"] == "same" and row["accepted"] == "yes")
    accept_wrong = sum(1 for row in rows if row["label"] == "wrong" and row["accepted"] == "yes")
    scenarios = sorted({row["scenario"] for row in rows})
    with path.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 patch benchmark evaluation\n")
        fp.write("=================================\n\n")
        fp.write(f"pairs: {len(rows)}\n")
        fp.write(f"same_accepts: {accept_same}/{total_same}\n")
        fp.write(f"wrong_accepts: {accept_wrong}/{total_wrong}\n\n")
        fp.write("by_scenario:\n")
        for scenario in scenarios:
            same = [row for row in rows if row["scenario"] == scenario and row["label"] == "same"]
            wrong = [row for row in rows if row["scenario"] == scenario and row["label"] == "wrong"]
            same_accept = sum(1 for row in same if row["accepted"] == "yes")
            wrong_accept = sum(1 for row in wrong if row["accepted"] == "yes")
            fp.write(
                f"- {scenario}: same={same_accept}/{len(same)} "
                f"wrong={wrong_accept}/{len(wrong)}\n"
            )


def choose_mosaic_source(args: argparse.Namespace, rng: random.Random) -> SourceImage:
    sources = discover_sources(args.inputs)
    grouped = group_by_identity(sources)
    if args.identity:
        images = grouped.get(args.identity)
        if not images:
            raise ValueError(f"identity not found: {args.identity}")
        return sorted(images, key=lambda s: (s.impression, s.path.name))[0]

    identities = choose_identities(grouped, 1, rng)
    if not identities:
        raise ValueError("no source fingerprints found")
    images = sorted(grouped[identities[0]], key=lambda s: (s.impression, s.path.name))
    return images[0]


def feature_spread(features: list[feat.Feature]) -> float:
    if len(features) < 2:
        return 0.0
    mean_x = sum(feature.x for feature in features) / len(features)
    mean_y = sum(feature.y for feature in features) / len(features)
    variance = sum(
        (feature.x - mean_x) * (feature.x - mean_x)
        + (feature.y - mean_y) * (feature.y - mean_y)
        for feature in features
    ) / len(features)
    return math.sqrt(max(0.0, variance))


def build_mosaic_patches(args: argparse.Namespace, rng: random.Random) -> list[MosaicPatch]:
    if getattr(args, "patch_manifest", None):
        return load_mosaic_patch_manifest(args)

    source = choose_mosaic_source(args, rng)
    width, height, pixels = load_source_image(source.path)
    if args.sample_mode == "clustered":
        margin = int(math.ceil(math.hypot(args.patch_width, args.patch_height) / 2.0 + args.center_jitter + 4))
        base_x, base_y = valid_center(width, height, margin, rng)
    else:
        margin = int(math.ceil(math.hypot(args.patch_width, args.patch_height) / 2.0 + 4))
        base_x, base_y = 0.0, 0.0

    patches = []
    for index in range(args.patches):
        if args.sample_mode == "clustered":
            cx = base_x + rng.uniform(-args.center_jitter, args.center_jitter)
            cy = base_y + rng.uniform(-args.center_jitter, args.center_jitter)
            rotation = rng.uniform(-args.rotation_jitter, args.rotation_jitter)
        else:
            cx, cy = valid_center(width, height, margin, rng)
            rotation = rng.uniform(args.rotation_min, args.rotation_max)

        scenario = Scenario(
            name="mosaic",
            rotation_deg=rotation,
            dx=0.0,
            dy=0.0,
            contrast=args.contrast,
            brightness=args.brightness,
            noise=args.noise,
        )
        patch_pixels = patch_from_image(
            args.patch_width,
            args.patch_height,
            width,
            height,
            pixels,
            cx,
            cy,
            scenario,
            rng,
        )
        patches.append(
            MosaicPatch(
                index=index,
                name=f"patch-{index + 1:03d}",
                identity=source.identity,
                source=source,
                center_x=cx,
                center_y=cy,
                rotation_deg=rotation,
                pixels=patch_pixels,
                enhanced_pixels=prep.gabor_bank(args.patch_width, args.patch_height, patch_pixels),
                features=extract_pixels_features(patch_pixels, args),
            )
        )
    return patches


def load_mosaic_patch_manifest(args: argparse.Namespace) -> list[MosaicPatch]:
    manifest = args.patch_manifest.resolve()
    patches: list[MosaicPatch] = []
    with manifest.open("r", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            raw_path = manifest.parent / row["raw_path"]
            pixels = list(raw_path.read_bytes())
            expected = args.patch_width * args.patch_height
            if len(pixels) != expected:
                raise ValueError(
                    f"{raw_path} contains {len(pixels)} bytes; expected {expected}"
                )
            source_path = Path(row["source_image"])
            source = SourceImage(
                path=source_path,
                dataset=source_path.parent.name,
                identity=row["identity"],
                impression="",
            )
            patches.append(
                MosaicPatch(
                    index=int(row["index"]),
                    name=row["patch"],
                    identity=row["identity"],
                    source=source,
                    center_x=float(row["center_x"]),
                    center_y=float(row["center_y"]),
                    rotation_deg=float(row["rotation_deg"]),
                    pixels=pixels,
                    enhanced_pixels=prep.gabor_bank(
                        args.patch_width, args.patch_height, pixels
                    ),
                    features=extract_pixels_features(pixels, args),
                )
            )
    patches.sort(key=lambda patch: patch.index)
    if [patch.index for patch in patches] != list(range(len(patches))):
        raise ValueError("patch manifest indexes must be contiguous and zero-based")
    return patches


def match_mosaic_edge(a: MosaicPatch, b: MosaicPatch, args: argparse.Namespace) -> MosaicEdge:
    matches = feat.match_features(
        a.features,
        b.features,
        args.max_distance,
        args.ratio,
        args.mutual,
        args.spectral_weight,
        args.spectral_max_distance,
    )
    angle, tx, ty, inliers = feat.ransac_similarity(a.features, b.features, matches, args.ransac_error)
    inlier_count = len(inliers)
    residuals = feat.transform_residuals(a.features, b.features, inliers, angle, tx, ty)
    residual_rms = math.sqrt(sum(v * v for v in residuals) / len(residuals)) if residuals else 9999.0
    avg_hamming = (
        sum(feat.hamming_hex(a.features[i].descriptor, b.features[j].descriptor) for i, j, _ in inliers) / len(inliers)
        if inliers else 9999.0
    )
    avg_spectral = (
        sum(feat.spectral_distance(a.features[i].spectral, b.features[j].spectral) for i, j, _ in inliers) / len(inliers)
        if inliers else 9999.0
    )
    inlier_spread = min(
        feature_spread([a.features[i] for i, _j, _d in inliers]),
        feature_spread([b.features[j] for _i, j, _d in inliers]),
    )
    transform = SimilarityTransform(angle, tx, ty)
    overlap = patch_overlap_ratio(args.patch_width, args.patch_height, transform)
    neighbor_ratio, neighbor_hits, neighbor_total = feat.neighbor_consistency(
        a.features,
        b.features,
        inliers,
        angle,
        tx,
        ty,
    )
    geometry_score = edge_geometry_score(
        len(inliers),
        avg_hamming,
        residual_rms,
        args.ransac_error,
        overlap,
        neighbor_ratio,
    )
    cheap_base_candidate = (
        inlier_count >= args.edge_min_inliers
        and avg_hamming <= args.edge_max_hamming
        and residual_rms <= args.edge_max_residual
        and inlier_spread >= args.edge_min_spread
        and geometry_score >= args.edge_min_geometry
        and neighbor_ratio >= args.edge_min_neighbor
    )
    cheap_expand_candidate = (
        inlier_count >= args.expand_min_inliers
        and avg_hamming <= args.expand_max_hamming
        and avg_spectral <= args.expand_max_spectral
        and residual_rms <= args.expand_max_residual
        and inlier_spread >= args.expand_min_spread
        and geometry_score >= args.expand_min_geometry
        and neighbor_ratio >= args.expand_min_neighbor
    )
    if cheap_base_candidate or cheap_expand_candidate:
        overlap_ncc, overlap_pixels = image_overlap_ncc(
            args.patch_width,
            args.patch_height,
            a.enhanced_pixels,
            b.enhanced_pixels,
            transform,
            args.ncc_step,
        )
    else:
        overlap_ncc, overlap_pixels = 0.0, 0
    overlap_corr = abs(overlap_ncc)
    score = (
        inlier_count * 100.0
        + geometry_score
        - avg_hamming
        - residual_rms * 5.0
        - args.spectral_weight * avg_spectral
        + args.ncc_weight * overlap_corr
    )
    base_accepted = (
        inlier_count >= args.edge_min_inliers
        and avg_hamming <= args.edge_max_hamming
        and residual_rms <= args.edge_max_residual
        and inlier_spread >= args.edge_min_spread
        and overlap_pixels >= args.ncc_min_pixels
        and overlap_corr >= args.edge_min_corr
    )
    accepted = (
        base_accepted
        and geometry_score >= args.edge_min_geometry
        and neighbor_ratio >= args.edge_min_neighbor
    )
    return MosaicEdge(
        a=a.index,
        b=b.index,
        transform_ab=transform,
        inliers=inlier_count,
        avg_hamming=avg_hamming,
        avg_spectral=avg_spectral,
        residual_rms=residual_rms,
        inlier_spread=inlier_spread,
        overlap_ratio=overlap,
        overlap_ncc=overlap_ncc,
        overlap_corr=overlap_corr,
        overlap_pixels=overlap_pixels,
        neighbor_consistency=neighbor_ratio,
        neighbor_hits=neighbor_hits,
        neighbor_total=neighbor_total,
        geometry_score=geometry_score,
        score=score,
        accepted=accepted,
        base_accepted=base_accepted,
    )


def init_mosaic_worker(patches: list[MosaicPatch], args: argparse.Namespace) -> None:
    global _MOSAIC_PATCHES
    global _MOSAIC_ARGS
    _MOSAIC_PATCHES = patches
    _MOSAIC_ARGS = args


def mosaic_pair_task(task: MosaicPairTask) -> MosaicEdge:
    if _MOSAIC_ARGS is None:
        raise RuntimeError("mosaic worker was not initialized")
    return match_mosaic_edge(_MOSAIC_PATCHES[task.a], _MOSAIC_PATCHES[task.b], _MOSAIC_ARGS)


def run_mosaic_pairwise_matching(patches: list[MosaicPatch], args: argparse.Namespace) -> list[MosaicEdge]:
    tasks = [
        MosaicPairTask(a, b)
        for a in range(len(patches))
        for b in range(a + 1, len(patches))
    ]
    jobs = max(1, args.jobs)
    if jobs == 1:
        init_mosaic_worker(patches, args)
        return [mosaic_pair_task(task) for task in tasks]

    mp_context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=mp_context,
        initializer=init_mosaic_worker,
        initargs=(patches, args),
    ) as executor:
        return list(executor.map(mosaic_pair_task, tasks, chunksize=max(1, args.chunksize)))


def build_pose_graph(
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
    ground_truth: dict[int, SimilarityTransform],
) -> dict[int, SimilarityTransform]:
    if not patches:
        return {}

    adjacency: dict[int, list[tuple[int, SimilarityTransform, MosaicEdge]]] = {
        patch.index: [] for patch in patches
    }
    for edge in sorted(edges, key=lambda e: e.score, reverse=True):
        if not edge.accepted:
            continue
        adjacency[edge.a].append((edge.b, invert_transform(edge.transform_ab), edge))
        adjacency[edge.b].append((edge.a, edge.transform_ab, edge))

    anchor = max(patches, key=lambda p: len(adjacency[p.index])).index
    poses = {anchor: ground_truth[anchor]}
    queue = [anchor]
    while queue:
        current = queue.pop(0)
        for neighbor, current_to_neighbor_pose, _edge in adjacency[current]:
            if neighbor in poses:
                continue
            poses[neighbor] = compose_transform(poses[current], current_to_neighbor_pose)
            queue.append(neighbor)
    return poses


def accepted_adjacency(
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
) -> dict[int, list[tuple[int, SimilarityTransform, MosaicEdge]]]:
    adjacency: dict[int, list[tuple[int, SimilarityTransform, MosaicEdge]]] = {
        patch.index: [] for patch in patches
    }
    for edge in sorted(edges, key=lambda e: e.score, reverse=True):
        if not edge.accepted:
            continue
        adjacency[edge.a].append((edge.b, invert_transform(edge.transform_ab), edge))
        adjacency[edge.b].append((edge.a, edge.transform_ab, edge))
    return adjacency


def predicted_transform_between(
    adjacency: dict[int, list[tuple[int, SimilarityTransform, MosaicEdge]]],
    start: int,
    target: int,
) -> SimilarityTransform | None:
    queue: list[tuple[int, SimilarityTransform]] = [(start, SimilarityTransform(0.0, 0.0, 0.0))]
    seen = {start}
    while queue:
        current, start_to_current = queue.pop(0)
        if current == target:
            return start_to_current
        for neighbor, current_to_neighbor, _edge in adjacency[current]:
            if neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append((neighbor, compose_transform(start_to_current, current_to_neighbor)))
    return None


def relative_component_poses(
    component: list[int],
    adjacency: dict[int, list[tuple[int, SimilarityTransform, MosaicEdge]]],
) -> dict[int, SimilarityTransform]:
    anchor = component[0]
    poses = {anchor: SimilarityTransform(0.0, 0.0, 0.0)}
    queue = [anchor]
    while queue:
        current = queue.pop(0)
        for neighbor, current_to_neighbor, _edge in adjacency[current]:
            if neighbor not in component or neighbor in poses:
                continue
            poses[neighbor] = compose_transform(poses[current], current_to_neighbor)
            queue.append(neighbor)
    return poses


def edge_candidate_pose(
    edge: MosaicEdge,
    known_patch: int,
    known_pose: SimilarityTransform,
) -> tuple[int, SimilarityTransform] | None:
    if edge.a == known_patch:
        return edge.b, compose_transform(known_pose, invert_transform(edge.transform_ab))
    if edge.b == known_patch:
        return edge.a, compose_transform(known_pose, edge.transform_ab)
    return None


def is_expansion_candidate(edge: MosaicEdge, args: argparse.Namespace) -> bool:
    return (
        not edge.accepted
        and edge.inliers >= args.expand_min_inliers
        and edge.avg_hamming <= args.expand_max_hamming
        and edge.avg_spectral <= args.expand_max_spectral
        and edge.residual_rms <= args.expand_max_residual
        and edge.inlier_spread >= args.expand_min_spread
        and edge.overlap_pixels >= args.ncc_min_pixels
        and edge.overlap_corr >= args.expand_min_corr
        and edge.geometry_score >= args.expand_min_geometry
        and edge.neighbor_consistency >= args.expand_min_neighbor
    )


def best_pose_support(
    predictions: list[tuple[MosaicEdge, SimilarityTransform]],
    args: argparse.Namespace,
) -> list[tuple[MosaicEdge, SimilarityTransform]]:
    best: list[tuple[MosaicEdge, SimilarityTransform]] = []
    for _edge, pose in predictions:
        cluster = [
            (candidate_edge, candidate_pose)
            for candidate_edge, candidate_pose in predictions
            if transform_angle_error_deg(pose, candidate_pose) <= args.expand_angle_error
            and transform_translation_error(pose, candidate_pose) <= args.expand_translation_error
        ]
        if len(cluster) > len(best):
            best = cluster
        elif len(cluster) == len(best) and cluster:
            old_score = sum(edge.score - args.expand_spectral_weight * edge.avg_spectral for edge, _ in best)
            new_score = sum(edge.score - args.expand_spectral_weight * edge.avg_spectral for edge, _ in cluster)
            if new_score > old_score:
                best = cluster
    return best


def apply_component_expansion(patches: list[MosaicPatch], edges: list[MosaicEdge], args: argparse.Namespace) -> None:
    if not args.expand_components:
        return

    changed = True
    while changed:
        changed = False
        adjacency = accepted_adjacency(patches, edges)
        components = [component for component in connected_components(patches, edges) if len(component) >= 2]
        for component in components:
            component_set = set(component)
            poses = relative_component_poses(component, adjacency)
            grouped: dict[int, list[tuple[MosaicEdge, SimilarityTransform]]] = {}

            for edge in edges:
                if not is_expansion_candidate(edge, args):
                    continue
                a_inside = edge.a in component_set
                b_inside = edge.b in component_set
                if a_inside == b_inside:
                    continue
                known = edge.a if a_inside else edge.b
                if known not in poses:
                    continue
                predicted = edge_candidate_pose(edge, known, poses[known])
                if predicted is None:
                    continue
                outside, outside_pose = predicted
                grouped.setdefault(outside, []).append((edge, outside_pose))

            candidates = []
            for outside, predictions in grouped.items():
                support = best_pose_support(predictions, args)
                strong_support = sum(1 for edge, _pose in support if edge.inliers >= args.expand_strong_inliers)
                if len(support) >= args.expand_min_support and strong_support >= args.expand_min_strong_support:
                    support_score = sum(edge.score - args.expand_spectral_weight * edge.avg_spectral for edge, _ in support)
                    candidates.append((support_score, outside, support))

            if not candidates:
                continue

            candidates.sort(reverse=True, key=lambda item: item[0])
            _score, _outside, support = candidates[0]
            for edge, _pose in support:
                edge.accepted = True
                edge.expanded = True
            changed = True
            break


def apply_provisional_cycle_promotion(patches: list[MosaicPatch], edges: list[MosaicEdge], args: argparse.Namespace) -> None:
    if not args.promote_provisional:
        return

    changed = True
    while changed:
        changed = False
        adjacency = accepted_adjacency(patches, edges)
        candidates = sorted(
            [
                edge for edge in edges
                if edge.provisional
                and not edge.accepted
                and edge.inliers >= args.promote_min_inliers
                and edge.overlap_corr >= args.promote_min_corr
                and edge.inlier_spread >= args.promote_min_spread
                and edge.geometry_score >= args.promote_min_geometry
                and edge.neighbor_consistency >= args.promote_min_neighbor
            ],
            key=lambda e: e.score,
            reverse=True,
        )
        for edge in candidates:
            predicted = predicted_transform_between(adjacency, edge.a, edge.b)
            if predicted is None:
                continue
            expected = invert_transform(edge.transform_ab)
            if (
                transform_angle_error_deg(predicted, expected) <= args.promote_angle_error
                and transform_translation_error(predicted, expected) <= args.promote_translation_error
            ):
                edge.accepted = True
                edge.cycle_confirmed = True
                changed = True
                break


def apply_mosaic_edge_acceptance(patches: list[MosaicPatch], edges: list[MosaicEdge], args: argparse.Namespace) -> None:
    for edge in edges:
        edge.accepted = False
        edge.provisional = False
        edge.cycle_confirmed = False
        edge.expanded = False

    strong_edges = [
        edge for edge in edges
        if edge.base_accepted
        and edge.inliers >= args.edge_base_min_inliers
        and edge.overlap_corr >= args.edge_base_min_corr
        and edge.geometry_score >= args.edge_min_geometry
        and edge.neighbor_consistency >= args.edge_min_neighbor
    ]
    for edge in strong_edges:
        edge.accepted = True

    if not args.edge_cycle_confirm:
        for edge in edges:
            if edge.accepted:
                continue
            edge.accepted = (
                edge.base_accepted
                and edge.inliers >= args.edge_base_min_inliers
                and edge.overlap_corr >= args.edge_base_min_corr
                and edge.geometry_score >= args.edge_min_geometry
                and edge.neighbor_consistency >= args.edge_min_neighbor
            )
            edge.provisional = (
                not edge.accepted
                and edge.base_accepted
                and edge.geometry_score >= args.edge_min_geometry
                and edge.neighbor_consistency >= args.edge_min_neighbor
            )
        apply_provisional_cycle_promotion(patches, edges, args)
        apply_component_expansion(patches, edges, args)
        return

    accepted = [edge for edge in edges if edge.accepted]
    changed = True
    while changed:
        changed = False
        adjacency = accepted_adjacency(patches, accepted)
        candidates = sorted(
            [
                edge for edge in edges
                if not edge.accepted
                and edge.base_accepted
                and edge.inliers >= args.edge_cycle_min_inliers
                and edge.geometry_score >= args.edge_cycle_min_geometry
                and edge.neighbor_consistency >= args.edge_cycle_min_neighbor
            ],
            key=lambda e: e.score,
            reverse=True,
        )
        for edge in candidates:
            predicted = predicted_transform_between(adjacency, edge.a, edge.b)
            if predicted is None:
                continue
            expected = invert_transform(edge.transform_ab)
            if (
                transform_angle_error_deg(predicted, expected) <= args.edge_cycle_angle_error
                and transform_translation_error(predicted, expected) <= args.edge_cycle_translation_error
            ):
                edge.accepted = True
                edge.cycle_confirmed = True
                accepted.append(edge)
                changed = True
                break

    apply_provisional_cycle_promotion(patches, edges, args)
    apply_component_expansion(patches, edges, args)


def connected_components(
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
) -> list[list[int]]:
    adjacency = accepted_adjacency(patches, edges)
    seen: set[int] = set()
    components: list[list[int]] = []
    for patch in patches:
        if patch.index in seen:
            continue
        queue = [patch.index]
        seen.add(patch.index)
        component = []
        while queue:
            current = queue.pop(0)
            component.append(current)
            for neighbor, _transform, _edge in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    components.sort(key=lambda c: (-len(c), c[0]))
    return components


def component_ids(components: list[list[int]]) -> dict[int, int]:
    ids: dict[int, int] = {}
    for index, component in enumerate(components, start=1):
        for patch_index in component:
            ids[patch_index] = index
    return ids


def build_component_pose_graphs(
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
    ground_truth: dict[int, SimilarityTransform],
) -> dict[int, SimilarityTransform]:
    adjacency = accepted_adjacency(patches, edges)
    poses: dict[int, SimilarityTransform] = {}
    for component in connected_components(patches, edges):
        if len(component) < 2:
            continue
        anchor = max(component, key=lambda idx: len(adjacency[idx]))
        poses[anchor] = ground_truth[anchor]
        queue = [anchor]
        while queue:
            current = queue.pop(0)
            for neighbor, current_to_neighbor_pose, _edge in adjacency[current]:
                if neighbor in poses:
                    continue
                poses[neighbor] = compose_transform(poses[current], current_to_neighbor_pose)
                queue.append(neighbor)
    return poses


def write_mosaic_outputs(
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
    poses: dict[int, SimilarityTransform],
    ground_truth: dict[int, SimilarityTransform],
    args: argparse.Namespace,
) -> None:
    patch_dir = args.output_dir / "patches"
    descriptor_dir = args.output_dir / "descriptors"
    patch_dir.mkdir(parents=True, exist_ok=True)
    for patch in patches:
        (patch_dir / f"{patch.name}.raw").write_bytes(bytes(patch.pixels))
        prep.write_pgm(patch_dir / f"{patch.name}.pgm", args.patch_width, args.patch_height, patch.pixels)
        if args.descriptor_visuals:
            write_feature_contact_sheets(
                patch,
                descriptor_dir,
                args.patch_width,
                args.patch_height,
                args.descriptor_visual_limit,
            )

    gt_width, gt_height, gt_pixels, gt_offsets = render_pose_mosaic(
        patches,
        ground_truth,
        args.patch_width,
        args.patch_height,
    )
    est_width, est_height, est_pixels, est_offsets = render_pose_mosaic(
        patches,
        poses,
        args.patch_width,
        args.patch_height,
    )
    prep.write_pgm(args.output_dir / "mosaic-ground-truth.pgm", gt_width, gt_height, gt_pixels)
    prep.write_pgm(args.output_dir / "mosaic-estimated.pgm", est_width, est_height, est_pixels)
    components = connected_components(patches, edges)
    comp_ids = component_ids(components)

    with (args.output_dir / "patches.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "patch",
            "component_id",
            "component_size",
            "identity",
            "source_image",
            "center_x",
            "center_y",
            "rotation_deg",
            "features",
            "estimated",
            "gt_x",
            "gt_y",
            "est_x",
            "est_y",
            "angle_error_deg",
            "translation_error",
        ])
        writer.writeheader()
        for patch in patches:
            gt = ground_truth[patch.index]
            pose = poses.get(patch.index)
            component_id = comp_ids.get(patch.index, 0)
            component_size = len(components[component_id - 1]) if component_id else 0
            writer.writerow({
                "patch": patch.name,
                "component_id": str(component_id),
                "component_size": str(component_size),
                "identity": patch.identity,
                "source_image": str(patch.source.path),
                "center_x": f"{patch.center_x:.2f}",
                "center_y": f"{patch.center_y:.2f}",
                "rotation_deg": f"{patch.rotation_deg:.2f}",
                "features": str(len(patch.features)),
                "estimated": "yes" if pose else "no",
                "gt_x": f"{gt_offsets.get(patch.index, (0.0, 0.0))[0]:.2f}",
                "gt_y": f"{gt_offsets.get(patch.index, (0.0, 0.0))[1]:.2f}",
                "est_x": f"{est_offsets.get(patch.index, (0.0, 0.0))[0]:.2f}" if pose else "",
                "est_y": f"{est_offsets.get(patch.index, (0.0, 0.0))[1]:.2f}" if pose else "",
                "angle_error_deg": f"{transform_angle_error_deg(pose, gt):.2f}" if pose else "",
                "translation_error": f"{transform_translation_error(pose, gt):.2f}" if pose else "",
            })

    with (args.output_dir / "pairwise-matches.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "a",
            "b",
            "component_id",
            "accepted",
            "base_accepted",
            "provisional",
            "cycle_confirmed",
            "expanded",
            "inliers",
            "avg_hamming",
            "avg_spectral",
            "residual_rms",
            "inlier_spread",
            "overlap_ratio",
            "overlap_ncc",
            "overlap_corr",
            "overlap_pixels",
            "neighbor_consistency",
            "neighbor_hits",
            "neighbor_total",
            "geometry_score",
            "score",
            "angle_deg",
            "tx",
            "ty",
            "gt_angle_error_deg",
            "gt_translation_error",
        ])
        writer.writeheader()
        for edge in sorted(edges, key=lambda e: (not e.accepted, -e.score)):
            gt_ab = compose_transform(invert_transform(ground_truth[edge.b]), ground_truth[edge.a])
            edge_component = comp_ids.get(edge.a, 0) if edge.accepted and comp_ids.get(edge.a) == comp_ids.get(edge.b) else 0
            writer.writerow({
                "a": patches[edge.a].name,
                "b": patches[edge.b].name,
                "component_id": str(edge_component),
                "accepted": "yes" if edge.accepted else "no",
                "base_accepted": "yes" if edge.base_accepted else "no",
                "provisional": "yes" if edge.provisional else "no",
                "cycle_confirmed": "yes" if edge.cycle_confirmed else "no",
                "expanded": "yes" if edge.expanded else "no",
                "inliers": str(edge.inliers),
                "avg_hamming": f"{edge.avg_hamming:.2f}",
                "avg_spectral": f"{edge.avg_spectral:.4f}",
                "residual_rms": f"{edge.residual_rms:.2f}",
                "inlier_spread": f"{edge.inlier_spread:.2f}",
                "overlap_ratio": f"{edge.overlap_ratio:.3f}",
                "overlap_ncc": f"{edge.overlap_ncc:.4f}",
                "overlap_corr": f"{edge.overlap_corr:.4f}",
                "overlap_pixels": str(edge.overlap_pixels),
                "neighbor_consistency": f"{edge.neighbor_consistency:.3f}",
                "neighbor_hits": str(edge.neighbor_hits),
                "neighbor_total": str(edge.neighbor_total),
                "geometry_score": f"{edge.geometry_score:.2f}",
                "score": f"{edge.score:.2f}",
                "angle_deg": f"{math.degrees(edge.transform_ab.angle):.2f}",
                "tx": f"{edge.transform_ab.tx:.2f}",
                "ty": f"{edge.transform_ab.ty:.2f}",
                "gt_angle_error_deg": f"{transform_angle_error_deg(edge.transform_ab, gt_ab):.2f}",
                "gt_translation_error": f"{transform_translation_error(edge.transform_ab, gt_ab):.2f}",
            })


def write_mosaic_report(
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
    poses: dict[int, SimilarityTransform],
    ground_truth: dict[int, SimilarityTransform],
    args: argparse.Namespace,
) -> None:
    accepted_edges = [edge for edge in edges if edge.accepted]
    base_edges = [edge for edge in edges if edge.base_accepted]
    provisional_edges = [edge for edge in edges if edge.provisional]
    cycle_edges = [edge for edge in edges if edge.cycle_confirmed]
    expanded_edges = [edge for edge in edges if edge.expanded]
    components = connected_components(patches, edges)
    nontrivial_components = [component for component in components if len(component) > 1]
    largest_component = len(components[0]) if components else 0
    comp_ids = component_ids(components)
    comp_sizes = {
        patch_index: len(components[component_id - 1])
        for patch_index, component_id in comp_ids.items()
    }
    estimated = [patch for patch in patches if patch.index in poses]
    linked_estimated = [patch for patch in estimated if comp_sizes.get(patch.index, 0) > 1]
    angle_errors = [transform_angle_error_deg(poses[p.index], ground_truth[p.index]) for p in linked_estimated]
    translation_errors = [transform_translation_error(poses[p.index], ground_truth[p.index]) for p in linked_estimated]
    with (args.output_dir / "mosaic-report.txt").open("w", encoding="utf-8") as fp:
        fp.write("FT9201 mosaic simulation\n")
        fp.write("========================\n\n")
        fp.write(f"patch_size: {args.patch_width}x{args.patch_height}\n")
        fp.write(f"patches: {len(patches)}\n")
        fp.write(f"estimated_patches: {len(estimated)}\n")
        fp.write(f"linked_estimated_patches: {len(linked_estimated)}\n")
        fp.write(f"pairwise_edges: {len(edges)}\n")
        fp.write(f"base_edges: {len(base_edges)}\n")
        fp.write(f"accepted_edges: {len(accepted_edges)}\n")
        fp.write(f"provisional_edges: {len(provisional_edges)}\n")
        fp.write(f"cycle_confirmed_edges: {len(cycle_edges)}\n")
        fp.write(f"expanded_edges: {len(expanded_edges)}\n")
        fp.write(f"components: {len(components)}\n")
        fp.write(f"nontrivial_components: {len(nontrivial_components)}\n")
        fp.write(f"largest_component: {largest_component}\n")
        fp.write("component_sizes: ")
        fp.write(",".join(str(len(component)) for component in components))
        fp.write("\n")
        fp.write(f"place_components: {'yes' if args.place_components else 'no'}\n")
        fp.write(f"sample_mode: {args.sample_mode}\n")
        fp.write(f"center_jitter: {args.center_jitter:.2f}\n")
        fp.write(f"rotation_jitter: {args.rotation_jitter:.2f}\n")
        if args.sample_mode == "random":
            fp.write(f"rotation_min: {args.rotation_min:.2f}\n")
            fp.write(f"rotation_max: {args.rotation_max:.2f}\n")
        fp.write(f"max_features: {args.max_features}\n")
        fp.write(f"edge_min_inliers: {args.edge_min_inliers}\n")
        fp.write(f"edge_base_min_inliers: {args.edge_base_min_inliers}\n")
        fp.write(f"edge_strong_inliers: {args.edge_strong_inliers}\n")
        fp.write(f"edge_min_spread: {args.edge_min_spread:.2f}\n")
        fp.write(f"edge_min_geometry: {args.edge_min_geometry:.2f}\n")
        fp.write(f"edge_min_neighbor: {args.edge_min_neighbor:.3f}\n")
        fp.write(f"edge_min_corr: {args.edge_min_corr:.3f}\n")
        fp.write(f"edge_base_min_corr: {args.edge_base_min_corr:.3f}\n")
        fp.write(f"ncc_min_pixels: {args.ncc_min_pixels}\n")
        fp.write(f"edge_cycle_confirm: {'yes' if args.edge_cycle_confirm else 'no'}\n")
        fp.write(f"edge_cycle_min_inliers: {args.edge_cycle_min_inliers}\n")
        fp.write(f"promote_provisional: {'yes' if args.promote_provisional else 'no'}\n")
        fp.write(f"promote_min_inliers: {args.promote_min_inliers}\n")
        fp.write(f"promote_min_corr: {args.promote_min_corr:.3f}\n")
        fp.write(f"promote_min_spread: {args.promote_min_spread:.2f}\n")
        fp.write(f"promote_min_geometry: {args.promote_min_geometry:.2f}\n")
        fp.write(f"promote_min_neighbor: {args.promote_min_neighbor:.3f}\n")
        fp.write(f"promote_angle_error: {args.promote_angle_error:.2f}\n")
        fp.write(f"promote_translation_error: {args.promote_translation_error:.2f}\n")
        fp.write(f"expand_components: {'yes' if args.expand_components else 'no'}\n")
        if args.expand_components:
            fp.write(f"expand_min_support: {args.expand_min_support}\n")
            fp.write(f"expand_min_inliers: {args.expand_min_inliers}\n")
            fp.write(f"expand_strong_inliers: {args.expand_strong_inliers}\n")
            fp.write(f"expand_min_strong_support: {args.expand_min_strong_support}\n")
            fp.write(f"expand_min_spread: {args.expand_min_spread:.2f}\n")
            fp.write(f"expand_min_geometry: {args.expand_min_geometry:.2f}\n")
            fp.write(f"expand_min_neighbor: {args.expand_min_neighbor:.3f}\n")
            fp.write(f"expand_min_corr: {args.expand_min_corr:.3f}\n")
            fp.write(f"expand_max_residual: {args.expand_max_residual:.2f}\n")
            fp.write(f"expand_angle_error: {args.expand_angle_error:.2f}\n")
            fp.write(f"expand_translation_error: {args.expand_translation_error:.2f}\n")
        if linked_estimated:
            fp.write(f"mean_angle_error_deg: {sum(angle_errors) / len(angle_errors):.2f}\n")
            fp.write(f"max_angle_error_deg: {max(angle_errors):.2f}\n")
            fp.write(f"mean_translation_error: {sum(translation_errors) / len(translation_errors):.2f}\n")
            fp.write(f"max_translation_error: {max(translation_errors):.2f}\n")
        else:
            fp.write("mean_angle_error_deg: n/a\n")
            fp.write("max_angle_error_deg: n/a\n")
            fp.write("mean_translation_error: n/a\n")
            fp.write("max_translation_error: n/a\n")
        fp.write("\noutputs:\n")
        fp.write("- patches.csv\n")
        fp.write("- pairwise-matches.csv\n")
        fp.write("- mosaic-ground-truth.pgm\n")
        fp.write("- mosaic-estimated.pgm\n")
        if args.descriptor_visuals:
            fp.write("- descriptors/*-features.pgm\n")
            fp.write("- descriptors/*-descriptor-bits.pgm\n")
            fp.write("- descriptors/*-spectral.pgm\n")
        write_program_arguments(fp)


def validate_mosaic_args(args: argparse.Namespace) -> bool:
    if not validate_patch_size(args):
        return False
    if args.patches < 2:
        print("--patches must be at least 2")
        return False
    if args.sample_mode == "random" and args.rotation_max <= args.rotation_min:
        print("--rotation-max must be greater than --rotation-min")
        return False
    if args.jobs < 1:
        print("--jobs must be at least 1")
        return False
    if args.chunksize < 1:
        print("--chunksize must be at least 1")
        return False
    return True


def run_mosaic_simulation(args: argparse.Namespace) -> tuple[
    list[MosaicPatch],
    list[MosaicEdge],
    dict[int, SimilarityTransform],
    dict[int, SimilarityTransform],
    float,
]:
    started = time.monotonic()

    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patches = build_mosaic_patches(args, rng)
    edges = run_mosaic_pairwise_matching(patches, args)
    apply_mosaic_edge_acceptance(patches, edges, args)
    ground_truth = {
        patch.index: patch_to_source_transform(
            args.patch_width,
            args.patch_height,
            patch.center_x,
            patch.center_y,
            patch.rotation_deg,
        )
        for patch in patches
    }
    poses = build_pose_graph(patches, edges, ground_truth)
    if args.place_components:
        poses = build_component_pose_graphs(patches, edges, ground_truth)
    write_mosaic_outputs(patches, edges, poses, ground_truth, args)
    write_mosaic_report(patches, edges, poses, ground_truth, args)
    return patches, edges, poses, ground_truth, time.monotonic() - started


def mosaic_summary_row(
    run_id: str,
    identity: str,
    seed: int,
    patches: list[MosaicPatch],
    edges: list[MosaicEdge],
    poses: dict[int, SimilarityTransform],
    ground_truth: dict[int, SimilarityTransform],
    runtime_s: float,
    args: argparse.Namespace,
) -> dict[str, str]:
    accepted = [edge for edge in edges if edge.accepted]
    expanded = [edge for edge in edges if edge.expanded]
    provisional = [edge for edge in edges if edge.provisional]
    components = connected_components(patches, edges)
    nontrivial = [component for component in components if len(component) > 1]
    bad_edges = [
        edge for edge in accepted
        if transform_angle_error_deg(
            edge.transform_ab,
            compose_transform(invert_transform(ground_truth[edge.b]), ground_truth[edge.a]),
        ) > args.audit_max_angle
        or transform_translation_error(
            edge.transform_ab,
            compose_transform(invert_transform(ground_truth[edge.b]), ground_truth[edge.a]),
        ) > args.audit_max_translation
    ]
    linked_patches = [
        patch for patch in patches
        if patch.index in poses and len(components[component_ids(components)[patch.index] - 1]) > 1
    ]
    angle_errors = [transform_angle_error_deg(poses[p.index], ground_truth[p.index]) for p in linked_patches]
    translation_errors = [transform_translation_error(poses[p.index], ground_truth[p.index]) for p in linked_patches]
    return {
        "run_id": run_id,
        "identity": identity,
        "seed": str(seed),
        "output_dir": str(args.output_dir),
        "patches": str(len(patches)),
        "pairwise_edges": str(len(edges)),
        "accepted_edges": str(len(accepted)),
        "expanded_edges": str(len(expanded)),
        "provisional_edges": str(len(provisional)),
        "bad_accepted_edges": str(len(bad_edges)),
        "estimated_patches": str(len(poses)),
        "linked_estimated_patches": str(len(linked_patches)),
        "components": str(len(components)),
        "nontrivial_components": str(len(nontrivial)),
        "largest_component": str(len(components[0]) if components else 0),
        "mean_angle_error_deg": f"{sum(angle_errors) / len(angle_errors):.2f}" if angle_errors else "",
        "max_angle_error_deg": f"{max(angle_errors):.2f}" if angle_errors else "",
        "mean_translation_error": f"{sum(translation_errors) / len(translation_errors):.2f}" if translation_errors else "",
        "max_translation_error": f"{max(translation_errors):.2f}" if translation_errors else "",
        "runtime_s": f"{runtime_s:.2f}",
        "jobs": str(max(1, args.jobs)),
        "edge_min_corr": f"{args.edge_min_corr:.3f}",
        "edge_base_min_corr": f"{args.edge_base_min_corr:.3f}",
        "edge_min_inliers": str(args.edge_min_inliers),
        "edge_base_min_inliers": str(args.edge_base_min_inliers),
        "edge_max_hamming": f"{args.edge_max_hamming:.2f}",
        "edge_min_spread": f"{args.edge_min_spread:.2f}",
    }


def command_mosaic_sim(args: argparse.Namespace) -> int:
    if not validate_mosaic_args(args):
        return 1

    patches, edges, poses, ground_truth, runtime_s = run_mosaic_simulation(args)
    print(f"mosaic simulation complete: {args.output_dir}")
    print(f"patches: {len(patches)}")
    print(f"accepted edges: {sum(1 for edge in edges if edge.accepted)}/{len(edges)}")
    print(f"components: {len(connected_components(patches, edges))}")
    print(f"estimated patches: {len(poses)}/{len(patches)}")
    print(f"jobs: {max(1, args.jobs)}")
    print(f"runtime_s: {runtime_s:.2f}")
    return 0


def parse_seed_list(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        seeds.append(int(part))
    return seeds


def safe_name(value: str) -> str:
    out = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "run"


def mosaic_batch_identities(args: argparse.Namespace) -> list[str]:
    if args.identity:
        return args.identity
    sources = discover_sources(args.inputs)
    grouped = group_by_identity(sources)
    rng = random.Random(args.batch_seed)
    return choose_identities(grouped, args.identities, rng)


def command_mosaic_batch(args: argparse.Namespace) -> int:
    if not validate_mosaic_args(args):
        return 1
    seeds = parse_seed_list(args.seeds)
    if not seeds:
        print("--seeds must contain at least one integer seed")
        return 1
    identities = mosaic_batch_identities(args)
    if not identities:
        print("no identities selected")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    total = len(identities) * len(seeds)
    run_index = 0
    for identity in identities:
        for seed in seeds:
            run_index += 1
            run_id = f"{safe_name(identity)}__seed-{seed}"
            run_args = copy.copy(args)
            run_args.identity = identity
            run_args.seed = seed
            run_args.output_dir = args.output_dir / run_id
            print(f"[{run_index}/{total}] mosaic-batch {identity} seed={seed}")
            patches, edges, poses, ground_truth, runtime_s = run_mosaic_simulation(run_args)
            row = mosaic_summary_row(run_id, identity, seed, patches, edges, poses, ground_truth, runtime_s, run_args)
            rows.append(row)
            print(
                "  accepted "
                f"{row['accepted_edges']}/{row['pairwise_edges']} "
                f"bad={row['bad_accepted_edges']} "
                f"estimated={row['estimated_patches']}/{row['patches']} "
                f"largest={row['largest_component']} "
                f"runtime_s={row['runtime_s']}"
            )

    summary_csv = args.output_dir / "mosaic-batch-summary.csv"
    fieldnames = [
        "run_id",
        "identity",
        "seed",
        "output_dir",
        "patches",
        "pairwise_edges",
        "accepted_edges",
        "expanded_edges",
        "provisional_edges",
        "bad_accepted_edges",
        "estimated_patches",
        "linked_estimated_patches",
        "components",
        "nontrivial_components",
        "largest_component",
        "mean_angle_error_deg",
        "max_angle_error_deg",
        "mean_translation_error",
        "max_translation_error",
        "runtime_s",
        "jobs",
        "edge_min_corr",
        "edge_base_min_corr",
        "edge_min_inliers",
        "edge_base_min_inliers",
        "edge_max_hamming",
        "edge_min_spread",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    bad_total = sum(int(row["bad_accepted_edges"]) for row in rows)
    estimated = [int(row["estimated_patches"]) for row in rows]
    largest = [int(row["largest_component"]) for row in rows]
    runtimes = [float(row["runtime_s"]) for row in rows]
    report = args.output_dir / "mosaic-batch-report.txt"
    with report.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 mosaic batch validation\n")
        fp.write("==============================\n\n")
        fp.write(f"runs: {len(rows)}\n")
        fp.write(f"identities: {len(identities)}\n")
        fp.write(f"seeds: {','.join(str(seed) for seed in seeds)}\n")
        fp.write(f"jobs: {max(1, args.jobs)}\n")
        fp.write(f"bad_accepted_edges_total: {bad_total}\n")
        if rows:
            fp.write(f"estimated_patches_min/median/max: {min(estimated)}/{median_int(estimated)}/{max(estimated)}\n")
            fp.write(f"largest_component_min/median/max: {min(largest)}/{median_int(largest)}/{max(largest)}\n")
            fp.write(f"runtime_s_mean: {sum(runtimes) / len(runtimes):.2f}\n")
        write_program_arguments(fp)
        fp.write("\noutputs:\n")
        fp.write("- mosaic-batch-summary.csv\n")
        fp.write("- <identity>__seed-<seed>/mosaic-report.txt\n")
        fp.write("- <identity>__seed-<seed>/pairwise-matches.csv\n")

    print(f"mosaic batch complete: {args.output_dir}")
    print(f"runs: {len(rows)}")
    print(f"bad accepted edges total: {bad_total}")
    print(f"wrote {summary_csv}")
    return 0


def median_int(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def build_gallery_patches(args: argparse.Namespace, rng: random.Random) -> list[GalleryPatch]:
    sources = discover_sources(args.inputs)
    grouped = group_by_identity(sources)
    identities = choose_identities(grouped, args.identities, rng)
    if len(identities) < 2:
        raise ValueError("need at least two identities")

    margin = int(math.ceil(math.hypot(args.patch_width, args.patch_height) / 2.0 + args.max_translation + 4))
    image_cache: dict[Path, tuple[int, int, list[int]]] = {}

    def load_cached(path: Path) -> tuple[int, int, list[int]]:
        if path not in image_cache:
            image_cache[path] = load_source_image(path)
        return image_cache[path]

    gallery: list[GalleryPatch] = []
    for identity in identities:
        images = sorted(grouped[identity], key=lambda s: (s.impression, s.path.name))
        source = images[0]
        width, height, pixels = load_cached(source.path)
        for patch_index in range(1, args.patches_per_identity + 1):
            cx, cy = valid_center(width, height, margin, rng)
            patch_pixels = patch_from_image(
                args.patch_width,
                args.patch_height,
                width,
                height,
                pixels,
                cx,
                cy,
                Scenario("enroll", 0, 0, 0),
                rng,
            )
            name = f"{identity.replace(':', '_')}_p{patch_index:03d}"
            gallery.append(
                GalleryPatch(
                    name=name,
                    identity=identity,
                    source=source,
                    center_x=cx,
                    center_y=cy,
                    pixels=patch_pixels,
                    features=extract_pixels_features(patch_pixels, args),
                )
            )
    return gallery


def init_rotation_worker(
    gallery: list[GalleryPatch],
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    global _ROTATION_GALLERY
    global _ROTATION_ARGS
    global _ROTATION_OUTPUT_DIR
    global _ROTATION_IMAGE_CACHE
    _ROTATION_GALLERY = gallery
    _ROTATION_ARGS = args
    _ROTATION_OUTPUT_DIR = output_dir
    _ROTATION_IMAGE_CACHE = {}


def rotation_trial_task(task: RotationTrial) -> dict[str, str]:
    if _ROTATION_ARGS is None or _ROTATION_OUTPUT_DIR is None:
        raise RuntimeError("rotation worker was not initialized")

    args = _ROTATION_ARGS
    rng = random.Random(task.seed)
    true_patch = _ROTATION_GALLERY[task.gallery_index]
    scenario = Scenario(
        name="rotation_sweep",
        rotation_deg=task.rotation_deg,
        dx=task.dx,
        dy=task.dy,
        contrast=args.contrast,
        brightness=args.brightness,
        noise=args.noise,
    )

    if args.rotation_source == "fingerprint":
        if true_patch.source.path not in _ROTATION_IMAGE_CACHE:
            _ROTATION_IMAGE_CACHE[true_patch.source.path] = load_source_image(true_patch.source.path)
        width, height, pixels = _ROTATION_IMAGE_CACHE[true_patch.source.path]
        probe_pixels = patch_from_image(
            args.patch_width,
            args.patch_height,
            width,
            height,
            pixels,
            true_patch.center_x,
            true_patch.center_y,
            scenario,
            rng,
        )
    else:
        probe_pixels = patch_from_patch(args.patch_width, args.patch_height, true_patch.pixels, scenario, rng)

    probe_name = f"trial-{task.trial:06d}"
    if args.save_patches:
        patch_dir = _ROTATION_OUTPUT_DIR / "patches"
        (patch_dir / f"{probe_name}.raw").write_bytes(bytes(probe_pixels))
        prep.write_pgm(patch_dir / f"{probe_name}.pgm", args.patch_width, args.patch_height, probe_pixels)

    probe_features = extract_pixels_features(probe_pixels, args)
    ranked = match_probe_to_gallery(probe_name, probe_features, _ROTATION_GALLERY, args)
    for index, row in enumerate(ranked, start=1):
        row["rank"] = str(index)

    top = ranked[0]
    correct_rows = [row for row in ranked if row["gallery"] == true_patch.name]
    correct_row = correct_rows[0] if correct_rows else top

    return {
        "trial": str(task.trial),
        "true_gallery": true_patch.name,
        "true_identity": true_patch.identity,
        "rotation_deg": f"{task.rotation_deg:.3f}",
        "abs_rotation_deg": f"{abs(task.rotation_deg):.3f}",
        "dx": f"{scenario.dx:.3f}",
        "dy": f"{scenario.dy:.3f}",
        "rotation_source": args.rotation_source,
        "patch_width": str(args.patch_width),
        "patch_height": str(args.patch_height),
        "probe_features": str(len(probe_features)),
        "top_gallery": top["gallery"],
        "top_identity": top["gallery_identity"],
        "top1_correct_gallery": "yes" if top["gallery"] == true_patch.name else "no",
        "top1_correct_identity": "yes" if top["gallery_identity"] == true_patch.identity else "no",
        "top_accepted": top["accepted"],
        "top_inliers": top["ransac_inliers"],
        "top_avg_inlier_hamming": top["avg_inlier_hamming"],
        "top_avg_inlier_spectral": top.get("avg_inlier_spectral", ""),
        "top_geometry_score": top["geometry_score"],
        "top_neighbor_consistency": top["neighbor_consistency"],
        "top_angle_deg": top["angle_deg"],
        "correct_rank": correct_row["rank"],
        "correct_accepted": correct_row["accepted"],
        "correct_inliers": correct_row["ransac_inliers"],
        "correct_avg_inlier_hamming": correct_row["avg_inlier_hamming"],
        "correct_avg_inlier_spectral": correct_row.get("avg_inlier_spectral", ""),
        "correct_geometry_score": correct_row["geometry_score"],
        "correct_neighbor_consistency": correct_row["neighbor_consistency"],
        "correct_angle_deg": correct_row["angle_deg"],
    }


def run_rotation_trials(
    tasks: list[RotationTrial],
    gallery: list[GalleryPatch],
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    jobs = max(1, args.jobs)
    if jobs == 1:
        init_rotation_worker(gallery, args, args.output_dir)
        return [rotation_trial_task(task) for task in tasks]

    mp_context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=mp_context,
        initializer=init_rotation_worker,
        initargs=(gallery, args, args.output_dir),
    ) as executor:
        return list(executor.map(rotation_trial_task, tasks, chunksize=max(1, args.chunksize)))


def build_rotation_tasks(
    gallery: list[GalleryPatch],
    args: argparse.Namespace,
    rng: random.Random,
) -> list[RotationTrial]:
    tasks: list[RotationTrial] = []
    trial = 1

    if args.trials_per_bin > 0:
        bin_start = args.rotation_min
        while bin_start < args.rotation_max:
            bin_end = min(bin_start + args.rotation_bin, args.rotation_max)
            for _ in range(args.trials_per_bin):
                tasks.append(RotationTrial(
                    trial=trial,
                    gallery_index=rng.randrange(len(gallery)),
                    rotation_deg=rng.uniform(bin_start, bin_end),
                    dx=rng.uniform(-args.translate_jitter, args.translate_jitter),
                    dy=rng.uniform(-args.translate_jitter, args.translate_jitter),
                    seed=rng.randrange(1 << 63),
                ))
                trial += 1
            bin_start = bin_end
        return tasks

    for trial in range(1, args.trials + 1):
        tasks.append(RotationTrial(
            trial=trial,
            gallery_index=rng.randrange(len(gallery)),
            rotation_deg=rng.uniform(args.rotation_min, args.rotation_max),
            dx=rng.uniform(-args.translate_jitter, args.translate_jitter),
            dy=rng.uniform(-args.translate_jitter, args.translate_jitter),
            seed=rng.randrange(1 << 63),
        ))
    return tasks


def command_rotation_sweep(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    if not validate_patch_size(args):
        return 1
    if args.rotation_max <= args.rotation_min:
        print("--rotation-max must be greater than --rotation-min")
        return 1
    if args.rotation_bin <= 0:
        print("--rotation-bin must be greater than zero")
        return 1
    if args.trials_per_bin < 0:
        print("--trials-per-bin must be zero or greater")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gallery = build_gallery_patches(args, rng)
    if not gallery:
        print("no gallery patches")
        return 1

    gallery_csv = args.output_dir / "gallery.csv"
    with gallery_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "gallery",
            "identity",
            "source_image",
            "patch_width",
            "patch_height",
            "center_x",
            "center_y",
            "features",
        ])
        writer.writeheader()
        for patch in gallery:
            writer.writerow({
                "gallery": patch.name,
                "identity": patch.identity,
                "source_image": str(patch.source.path),
                "patch_width": str(args.patch_width),
                "patch_height": str(args.patch_height),
                "center_x": f"{patch.center_x:.2f}",
                "center_y": f"{patch.center_y:.2f}",
                "features": str(len(patch.features)),
            })

    if args.save_patches:
        patch_dir = args.output_dir / "patches"
        patch_dir.mkdir(parents=True, exist_ok=True)
        for patch in gallery:
            (patch_dir / f"{patch.name}.raw").write_bytes(bytes(patch.pixels))
            prep.write_pgm(patch_dir / f"{patch.name}.pgm", args.patch_width, args.patch_height, patch.pixels)

    tasks = build_rotation_tasks(gallery, args, rng)
    rows = run_rotation_trials(tasks, gallery, args)

    results_csv = args.output_dir / "rotation-sweep.csv"
    fieldnames = [
        "trial",
        "true_gallery",
        "true_identity",
        "rotation_deg",
        "abs_rotation_deg",
        "dx",
        "dy",
        "rotation_source",
        "patch_width",
        "patch_height",
        "probe_features",
        "top_gallery",
        "top_identity",
        "top1_correct_gallery",
        "top1_correct_identity",
        "top_accepted",
        "top_inliers",
        "top_avg_inlier_hamming",
        "top_avg_inlier_spectral",
        "top_geometry_score",
        "top_neighbor_consistency",
        "top_angle_deg",
        "correct_rank",
        "correct_accepted",
        "correct_inliers",
        "correct_avg_inlier_hamming",
        "correct_avg_inlier_spectral",
        "correct_geometry_score",
        "correct_neighbor_consistency",
        "correct_angle_deg",
    ]
    with results_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_rotation_report(
        args.output_dir / "rotation-report.txt",
        rows,
        gallery,
        args.rotation_bin,
        args.jobs,
        args.trials_per_bin,
        args.patch_width,
        args.patch_height,
    )
    print(f"rotation sweep complete: {args.output_dir}")
    print(f"gallery patches: {len(gallery)}")
    print(f"trials: {len(rows)}")
    print(f"jobs: {max(1, args.jobs)}")
    print(f"wrote {results_csv}")
    return 0


def write_rotation_report(
    path: Path,
    rows: list[dict[str, str]],
    gallery: list[GalleryPatch],
    rotation_bin: float,
    jobs: int,
    trials_per_bin: int,
    patch_width: int,
    patch_height: int,
) -> None:
    top1_gallery = sum(1 for row in rows if row["top1_correct_gallery"] == "yes")
    top1_identity = sum(1 for row in rows if row["top1_correct_identity"] == "yes")
    accepted_correct = sum(
        1 for row in rows
        if row["top1_correct_gallery"] == "yes" and row["top_accepted"] == "yes"
    )
    bins: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        bin_index = int(float(row["abs_rotation_deg"]) // rotation_bin) if rotation_bin > 0 else 0
        bins.setdefault(bin_index, []).append(row)

    with path.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 rotation sweep\n")
        fp.write("=====================\n\n")
        fp.write(f"gallery_patches: {len(gallery)}\n")
        fp.write(f"patch_size: {patch_width}x{patch_height}\n")
        fp.write(f"trials: {len(rows)}\n")
        fp.write(f"jobs: {max(1, jobs)}\n")
        if trials_per_bin > 0:
            fp.write(f"sweep_mode: stratified\n")
            fp.write(f"trials_per_signed_bin: {trials_per_bin}\n")
        else:
            fp.write(f"sweep_mode: random\n")
        if rows:
            fp.write(f"rotation_source: {rows[0].get('rotation_source', '')}\n")
        fp.write(f"top1_gallery: {top1_gallery}/{len(rows)}\n")
        fp.write(f"top1_identity: {top1_identity}/{len(rows)}\n")
        fp.write(f"top1_gallery_and_accepted: {accepted_correct}/{len(rows)}\n\n")
        fp.write("by_abs_rotation:\n")
        for bin_index in sorted(bins):
            bucket = bins[bin_index]
            lo = bin_index * rotation_bin
            hi = lo + rotation_bin
            bg = sum(1 for row in bucket if row["top1_correct_gallery"] == "yes")
            bi = sum(1 for row in bucket if row["top1_correct_identity"] == "yes")
            ba = sum(
                1 for row in bucket
                if row["top1_correct_gallery"] == "yes" and row["top_accepted"] == "yes"
            )
            fp.write(
                f"- {lo:.1f}-{hi:.1f}: "
                f"top1_gallery={bg}/{len(bucket)} "
                f"top1_identity={bi}/{len(bucket)} "
                f"top1_gallery_and_accepted={ba}/{len(bucket)}\n"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build")
    build.add_argument("inputs", nargs="+", type=Path)
    build.add_argument("--output-dir", type=Path, default=Path("captures/patch-benchmark"))
    build.add_argument("--identities", type=int, default=20)
    build.add_argument("--patches-per-identity", type=int, default=2)
    build.add_argument("--seed", type=int, default=1)
    build.add_argument("--max-translation", type=float, default=12.0)
    build.add_argument(
        "--scenario",
        action="append",
        help="Scenario as name:rotation_deg:dx:dy[:contrast[:brightness[:noise]]]. May be repeated.",
    )
    patch_size_args(build)

    eval_cmd = sub.add_parser("eval")
    eval_cmd.add_argument("benchmark_dir", type=Path)
    eval_cmd.add_argument("--output-dir", type=Path, default=Path("captures/patch-benchmark-eval"))
    eval_cmd.add_argument("--limit-pairs", type=int, default=0)
    patch_size_args(eval_cmd)
    feature_args(eval_cmd)

    sweep = sub.add_parser("rotation-sweep")
    sweep.add_argument("inputs", nargs="+", type=Path)
    sweep.add_argument("--output-dir", type=Path, default=Path("captures/rotation-sweep"))
    sweep.add_argument("--identities", type=int, default=20)
    sweep.add_argument("--patches-per-identity", type=int, default=1)
    sweep.add_argument("--trials", type=int, default=100)
    sweep.add_argument(
        "--trials-per-bin",
        type=int,
        default=0,
        help="Run this many trials in every signed rotation bin; overrides --trials when non-zero.",
    )
    sweep.add_argument("--seed", type=int, default=1)
    sweep.add_argument("--rotation-min", type=float, default=-30.0)
    sweep.add_argument("--rotation-max", type=float, default=30.0)
    sweep.add_argument("--rotation-bin", type=float, default=5.0)
    sweep.add_argument("--translate-jitter", type=float, default=0.0)
    sweep.add_argument("--contrast", type=float, default=1.0)
    sweep.add_argument("--brightness", type=float, default=0.0)
    sweep.add_argument("--noise", type=float, default=0.0)
    sweep.add_argument("--max-translation", type=float, default=12.0)
    sweep.add_argument("--rotation-source", choices=["fingerprint", "patch"], default="fingerprint")
    sweep.add_argument("--save-patches", action="store_true")
    sweep.add_argument("--jobs", type=int, default=1, help="Number of worker processes for trial matching.")
    sweep.add_argument("--chunksize", type=int, default=4, help="Trial batch size sent to each worker process.")
    patch_size_args(sweep)
    feature_args(sweep)

    mosaic = sub.add_parser("mosaic-sim")
    mosaic.add_argument("inputs", nargs="+", type=Path)
    mosaic.add_argument("--output-dir", type=Path, default=Path("captures/mosaic-sim"))
    mosaic.add_argument("--identity", default="", help="Optional dataset identity, such as FVC2002_DB3_B:107.")
    mosaic.add_argument(
        "--patch-manifest",
        type=Path,
        help="Replay exact RAW patches from a Rust patch-corpus.csv instead of sampling.",
    )
    mosaic.add_argument("--patches", type=int, default=30)
    mosaic.add_argument("--sample-mode", choices=["clustered", "random"], default="clustered")
    mosaic.add_argument("--center-jitter", type=float, default=24.0)
    mosaic.add_argument("--rotation-jitter", type=float, default=25.0)
    mosaic.add_argument("--rotation-min", type=float, default=-180.0)
    mosaic.add_argument("--rotation-max", type=float, default=180.0)
    mosaic.add_argument("--seed", type=int, default=1)
    mosaic.add_argument("--contrast", type=float, default=1.0)
    mosaic.add_argument("--brightness", type=float, default=0.0)
    mosaic.add_argument("--noise", type=float, default=0.0)
    mosaic.add_argument("--edge-min-inliers", type=int, default=4)
    mosaic.add_argument("--edge-base-min-inliers", type=int, default=3)
    mosaic.add_argument("--edge-max-hamming", type=float, default=32.0)
    mosaic.add_argument("--edge-max-residual", type=float, default=8.0)
    mosaic.add_argument("--edge-strong-inliers", type=int, default=4)
    mosaic.add_argument("--edge-min-spread", type=float, default=8.0)
    mosaic.add_argument("--edge-min-geometry", type=float, default=0.0)
    mosaic.add_argument("--edge-min-neighbor", type=float, default=0.0)
    mosaic.add_argument("--edge-min-corr", type=float, default=-1.0)
    mosaic.add_argument("--edge-base-min-corr", type=float, default=0.75)
    mosaic.add_argument("--edge-cycle-confirm", action=argparse.BooleanOptionalAction, default=False)
    mosaic.add_argument("--edge-cycle-min-inliers", type=int, default=2)
    mosaic.add_argument("--edge-cycle-min-geometry", type=float, default=0.0)
    mosaic.add_argument("--edge-cycle-min-neighbor", type=float, default=0.0)
    mosaic.add_argument("--edge-cycle-angle-error", type=float, default=8.0)
    mosaic.add_argument("--edge-cycle-translation-error", type=float, default=12.0)
    mosaic.add_argument("--promote-provisional", action=argparse.BooleanOptionalAction, default=True)
    mosaic.add_argument("--promote-min-inliers", type=int, default=2)
    mosaic.add_argument("--promote-min-corr", type=float, default=0.65)
    mosaic.add_argument("--promote-min-spread", type=float, default=8.0)
    mosaic.add_argument("--promote-min-geometry", type=float, default=40.0)
    mosaic.add_argument("--promote-min-neighbor", type=float, default=0.25)
    mosaic.add_argument("--promote-angle-error", type=float, default=6.0)
    mosaic.add_argument("--promote-translation-error", type=float, default=8.0)
    mosaic.add_argument("--expand-components", action=argparse.BooleanOptionalAction, default=False)
    mosaic.add_argument("--expand-min-support", type=int, default=2)
    mosaic.add_argument("--expand-min-inliers", type=int, default=2)
    mosaic.add_argument("--expand-strong-inliers", type=int, default=3)
    mosaic.add_argument("--expand-min-strong-support", type=int, default=1)
    mosaic.add_argument("--expand-min-spread", type=float, default=8.0)
    mosaic.add_argument("--expand-max-hamming", type=float, default=48.0)
    mosaic.add_argument("--expand-max-spectral", type=float, default=9999.0)
    mosaic.add_argument("--expand-min-geometry", type=float, default=40.0)
    mosaic.add_argument("--expand-min-neighbor", type=float, default=0.25)
    mosaic.add_argument("--expand-min-corr", type=float, default=-1.0)
    mosaic.add_argument("--expand-max-residual", type=float, default=4.5)
    mosaic.add_argument("--expand-angle-error", type=float, default=8.0)
    mosaic.add_argument("--expand-translation-error", type=float, default=12.0)
    mosaic.add_argument("--expand-spectral-weight", type=float, default=20.0)
    mosaic.add_argument("--ncc-step", type=int, default=2)
    mosaic.add_argument("--ncc-min-pixels", type=int, default=20)
    mosaic.add_argument("--ncc-weight", type=float, default=50.0)
    mosaic.add_argument("--jobs", type=int, default=1, help="Number of worker processes for pairwise matching.")
    mosaic.add_argument("--chunksize", type=int, default=8, help="Pair batch size sent to each worker process.")
    mosaic.add_argument("--audit-max-angle", type=float, default=5.0)
    mosaic.add_argument("--audit-max-translation", type=float, default=8.0)
    mosaic.add_argument("--descriptor-visuals", action=argparse.BooleanOptionalAction, default=True)
    mosaic.add_argument("--descriptor-visual-limit", type=int, default=32)
    mosaic.add_argument(
        "--place-components",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Place every accepted-edge component independently for diagnostics.",
    )
    patch_size_args(mosaic)
    feature_args(mosaic)

    batch = sub.add_parser("mosaic-batch")
    batch.add_argument("inputs", nargs="+", type=Path)
    batch.add_argument("--output-dir", type=Path, default=Path("captures/mosaic-batch"))
    batch.add_argument("--identity", action="append", default=[], help="Identity to include. Can be repeated.")
    batch.add_argument("--identities", type=int, default=10, help="Number of identities to choose when --identity is not provided.")
    batch.add_argument("--batch-seed", type=int, default=1, help="Seed used only for choosing identities.")
    batch.add_argument("--seeds", default="1,2,3", help="Comma-separated per-run seeds.")
    batch.add_argument("--patches", type=int, default=30)
    batch.add_argument("--sample-mode", choices=["clustered", "random"], default="random")
    batch.add_argument("--center-jitter", type=float, default=24.0)
    batch.add_argument("--rotation-jitter", type=float, default=25.0)
    batch.add_argument("--rotation-min", type=float, default=-180.0)
    batch.add_argument("--rotation-max", type=float, default=180.0)
    batch.add_argument("--seed", type=int, default=1)
    batch.add_argument("--contrast", type=float, default=1.0)
    batch.add_argument("--brightness", type=float, default=0.0)
    batch.add_argument("--noise", type=float, default=0.0)
    batch.add_argument("--edge-min-inliers", type=int, default=2)
    batch.add_argument("--edge-base-min-inliers", type=int, default=3)
    batch.add_argument("--edge-max-hamming", type=float, default=40.0)
    batch.add_argument("--edge-max-residual", type=float, default=4.5)
    batch.add_argument("--edge-strong-inliers", type=int, default=4)
    batch.add_argument("--edge-min-spread", type=float, default=8.0)
    batch.add_argument("--edge-min-geometry", type=float, default=40.0)
    batch.add_argument("--edge-min-neighbor", type=float, default=0.25)
    batch.add_argument("--edge-min-corr", type=float, default=0.65)
    batch.add_argument("--edge-base-min-corr", type=float, default=0.75)
    batch.add_argument("--edge-cycle-confirm", action=argparse.BooleanOptionalAction, default=False)
    batch.add_argument("--edge-cycle-min-inliers", type=int, default=2)
    batch.add_argument("--edge-cycle-min-geometry", type=float, default=0.0)
    batch.add_argument("--edge-cycle-min-neighbor", type=float, default=0.0)
    batch.add_argument("--edge-cycle-angle-error", type=float, default=8.0)
    batch.add_argument("--edge-cycle-translation-error", type=float, default=12.0)
    batch.add_argument("--promote-provisional", action=argparse.BooleanOptionalAction, default=True)
    batch.add_argument("--promote-min-inliers", type=int, default=2)
    batch.add_argument("--promote-min-corr", type=float, default=0.65)
    batch.add_argument("--promote-min-spread", type=float, default=8.0)
    batch.add_argument("--promote-min-geometry", type=float, default=40.0)
    batch.add_argument("--promote-min-neighbor", type=float, default=0.25)
    batch.add_argument("--promote-angle-error", type=float, default=6.0)
    batch.add_argument("--promote-translation-error", type=float, default=8.0)
    batch.add_argument("--expand-components", action=argparse.BooleanOptionalAction, default=True)
    batch.add_argument("--expand-min-support", type=int, default=2)
    batch.add_argument("--expand-min-inliers", type=int, default=2)
    batch.add_argument("--expand-strong-inliers", type=int, default=3)
    batch.add_argument("--expand-min-strong-support", type=int, default=1)
    batch.add_argument("--expand-min-spread", type=float, default=8.0)
    batch.add_argument("--expand-max-hamming", type=float, default=64.0)
    batch.add_argument("--expand-max-spectral", type=float, default=9999.0)
    batch.add_argument("--expand-min-geometry", type=float, default=40.0)
    batch.add_argument("--expand-min-neighbor", type=float, default=0.25)
    batch.add_argument("--expand-min-corr", type=float, default=0.65)
    batch.add_argument("--expand-max-residual", type=float, default=4.5)
    batch.add_argument("--expand-angle-error", type=float, default=8.0)
    batch.add_argument("--expand-translation-error", type=float, default=12.0)
    batch.add_argument("--expand-spectral-weight", type=float, default=20.0)
    batch.add_argument("--ncc-step", type=int, default=2)
    batch.add_argument("--ncc-min-pixels", type=int, default=20)
    batch.add_argument("--ncc-weight", type=float, default=50.0)
    batch.add_argument("--jobs", type=int, default=1, help="Number of worker processes for pairwise matching within each run.")
    batch.add_argument("--chunksize", type=int, default=8, help="Pair batch size sent to each worker process.")
    batch.add_argument("--audit-max-angle", type=float, default=5.0)
    batch.add_argument("--audit-max-translation", type=float, default=8.0)
    batch.add_argument("--descriptor-visuals", action=argparse.BooleanOptionalAction, default=False)
    batch.add_argument("--descriptor-visual-limit", type=int, default=32)
    batch.add_argument(
        "--place-components",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Place every accepted-edge component independently for diagnostics.",
    )
    patch_size_args(batch)
    feature_args(batch)
    batch.set_defaults(max_features=64, spectral_weight=20.0, spectral_max_distance=0.8)

    args = parser.parse_args()
    if args.command == "build":
        return command_build(args)
    if args.command == "eval":
        return command_eval(args)
    if args.command == "rotation-sweep":
        return command_rotation_sweep(args)
    if args.command == "mosaic-sim":
        return command_mosaic_sim(args)
    if args.command == "mosaic-batch":
        return command_mosaic_batch(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
