#!/usr/bin/env python3
"""Extract experimental rotation-aware FT9201 local features."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import ft9201_preprocess as prep

WIDTH = 64
HEIGHT = 80


@dataclass
class Feature:
    x: int
    y: int
    angle: float
    response: float
    coherence: float
    descriptor: str
    descriptor_ones: int = 0
    descriptor_balance: float = 0.0
    patch_std: float = 0.0
    spectral: tuple[float, ...] = ()


@dataclass
class CorpusFrame:
    path: Path
    output_dir: Path
    features: list[Feature]


@dataclass
class CorpusEdge:
    a: tuple[int, int]
    b: tuple[int, int]
    distance: int
    pair_index: int


@dataclass
class GalleryFrame:
    name: str
    csv_path: Path
    features: list[Feature]


@dataclass
class DescriptorFrequency:
    close_count: int
    close_frame_count: int
    weight: float


@dataclass
class TemplateCandidate:
    name: str
    score: float
    strong_pairs: int
    feature_count: int
    spatial_bins: set[tuple[int, int]]
    orientation_bins: set[int]
    combined_bins: set[tuple[int, int, int]]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[int, int], tuple[int, int]] = {}

    def add(self, item: tuple[int, int]) -> None:
        if item not in self.parent:
            self.parent[item] = item

    def find(self, item: tuple[int, int]) -> tuple[int, int]:
        self.add(item)
        parent = self.parent[item]
        if parent != item:
            parent = self.find(parent)
            self.parent[item] = parent
        return parent

    def union(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def descriptor_pairs(count: int = 256, patch_side: int = 17) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    state = 0x5f3759df
    total = patch_side * patch_side
    while len(pairs) < count:
        state = (1103515245 * state + 12345) & 0x7fffffff
        a = state % total
        state = (1103515245 * state + 12345) & 0x7fffffff
        b = state % total
        ax = a % patch_side
        ay = a // patch_side
        bx = b % patch_side
        by = b // patch_side
        # Avoid very local comparisons; repeated ridges need spatially useful
        # pair tests.
        if (ax - bx) * (ax - bx) + (ay - by) * (ay - by) >= 16:
            pairs.append((a, b))
    return pairs


DESCRIPTOR_PAIRS = descriptor_pairs()
HYBRID_RANDOM_PAIRS = descriptor_pairs(128)


def cell_pairs(count: int = 96, cells: int = 5) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for sep in range(cells - 1, 0, -1):
        for ay in range(cells):
            for ax in range(cells):
                a = ay * cells + ax
                for by in range(cells):
                    for bx in range(cells):
                        b = by * cells + bx
                        if a >= b:
                            continue
                        dx = ax - bx
                        dy = ay - by
                        if dx * dx + dy * dy >= sep * sep:
                            pairs.append((a, b))
                            if len(pairs) >= count:
                                return pairs
    return pairs


CELL_PAIRS = cell_pairs()


def sobel_magnitude(width: int, height: int, pixels: list[int]) -> list[float]:
    gx, gy = prep.sobel_gradients(width, height, pixels)
    return [math.sqrt(gx[i] * gx[i] + gy[i] * gy[i]) for i in range(width * height)]


def nonmax_keypoints(
    width: int,
    height: int,
    response: list[float],
    coherence: list[float],
    border: int,
    max_features: int,
    min_response_pct: float,
    min_coherence: float,
    foreground: list[float],
    foreground_enabled: bool,
    min_foreground_center: float,
    min_foreground_support: float,
    radius: int = 4,
) -> list[tuple[int, int, float]]:
    ordered = sorted(response)
    threshold = ordered[int((len(ordered) - 1) * min_response_pct / 100.0)]
    candidates: list[tuple[float, int, int]] = []

    for y in range(border, height - border):
        for x in range(border, width - border):
            i = y * width + x
            value = response[i]
            if value < threshold or coherence[i] < min_coherence:
                continue
            if foreground_enabled:
                support = 0.0
                for yy in range(y - 8, y + 9):
                    row = yy * width
                    for xx in range(x - 8, x + 9):
                        support += foreground[row + xx]
                support /= 17 * 17
                if foreground[i] < min_foreground_center or support < min_foreground_support:
                    continue
            local_max = True
            for yy in range(max(border, y - radius), min(height - border, y + radius + 1)):
                row = yy * width
                for xx in range(max(border, x - radius), min(width - border, x + radius + 1)):
                    if response[row + xx] > value:
                        local_max = False
                        break
                if not local_max:
                    break
            if local_max:
                candidates.append((value * (0.5 + coherence[i]), x, y))

    candidates.sort(reverse=True)
    selected: list[tuple[int, int, float]] = []
    min_dist2 = radius * radius
    for score, x, y in candidates:
        if all((x - sx) * (x - sx) + (y - sy) * (y - sy) >= min_dist2 for sx, sy, _ in selected):
            selected.append((x, y, score))
            if len(selected) >= max_features:
                break

    return selected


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


def sample_oriented_patch(
    width: int,
    height: int,
    pixels: list[int],
    x: int,
    y: int,
    angle: float,
    radius: int = 8,
) -> list[float]:
    ca = math.cos(angle)
    sa = math.sin(angle)
    vals: list[float] = []
    for py in range(-radius, radius + 1):
        for px in range(-radius, radius + 1):
            # Coordinates are expressed in the local ridge frame. Rotating the
            # sampling grid by -angle makes the descriptor invariant to image
            # rotation, modulo the quality of the local orientation estimate.
            sx = x + px * ca - py * sa
            sy = y + px * sa + py * ca
            vals.append(sample_bilinear(width, height, pixels, sx, sy))
    return vals


def descriptor_stats_hex(desc: str) -> tuple[int, float]:
    ones = sum(int(ch, 16).bit_count() for ch in desc)
    total_bits = len(desc) * 4
    if total_bits == 0:
        return 0, 0.0
    ratio = ones / total_bits
    return ones, min(ratio, 1.0 - ratio) * 2.0


def bits_to_hex(bits: list[str]) -> str:
    out = []
    for i in range(0, len(bits), 4):
        nibble = bits[i:i + 4]
        while len(nibble) < 4:
            nibble.append("0")
        out.append(f"{int(''.join(nibble), 2):x}")
    return "".join(out)


def normalized_patch(vals: list[float]) -> tuple[list[float], float]:
    mean = sum(vals) / len(vals)
    var = sum((v - mean) * (v - mean) for v in vals) / len(vals)
    std = math.sqrt(max(var, 1.0))
    return [(v - mean) / std for v in vals], std


def spectral_descriptor_from_patch(vals: list[float], patch_side: int = 17, coeffs: int = 5) -> tuple[float, ...]:
    norm, _std = normalized_patch(vals)
    windowed = []
    for y in range(patch_side):
        wy = 0.5 - 0.5 * math.cos(2.0 * math.pi * y / (patch_side - 1))
        for x in range(patch_side):
            wx = 0.5 - 0.5 * math.cos(2.0 * math.pi * x / (patch_side - 1))
            windowed.append(norm[y * patch_side + x] * wx * wy)

    values = []
    for v in range(coeffs):
        cv = math.sqrt(1.0 / patch_side) if v == 0 else math.sqrt(2.0 / patch_side)
        for u in range(coeffs):
            if u == 0 and v == 0:
                continue
            cu = math.sqrt(1.0 / patch_side) if u == 0 else math.sqrt(2.0 / patch_side)
            total = 0.0
            for y in range(patch_side):
                row = y * patch_side
                y_basis = math.cos(math.pi * (2 * y + 1) * v / (2.0 * patch_side))
                for x in range(patch_side):
                    x_basis = math.cos(math.pi * (2 * x + 1) * u / (2.0 * patch_side))
                    total += windowed[row + x] * x_basis * y_basis
            values.append(math.log1p(abs(cu * cv * total)))

    norm_factor = math.sqrt(sum(v * v for v in values))
    if norm_factor <= 1e-9:
        return tuple(0.0 for _ in values)
    return tuple(v / norm_factor for v in values)


def spectral_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    return math.sqrt(sum((a[i] - b[i]) * (a[i] - b[i]) for i in range(n)))


def spectral_to_text(values: tuple[float, ...]) -> str:
    return ";".join(f"{value:.5f}" for value in values)


def spectral_from_text(text: str) -> tuple[float, ...]:
    if not text:
        return ()
    return tuple(float(part) for part in text.split(";") if part)


def patch_cell_stats(norm: list[float], patch_side: int = 17, cells: int = 5) -> tuple[list[float], list[float]]:
    sums = [0.0] * (cells * cells)
    grad_sums = [0.0] * (cells * cells)
    counts = [0] * (cells * cells)
    for y in range(patch_side):
        cy = min(cells - 1, y * cells // patch_side)
        for x in range(patch_side):
            cx = min(cells - 1, x * cells // patch_side)
            idx = cy * cells + cx
            i = y * patch_side + x
            sums[idx] += norm[i]
            counts[idx] += 1
            if 0 < x < patch_side - 1 and 0 < y < patch_side - 1:
                gx = norm[i + 1] - norm[i - 1]
                gy = norm[i + patch_side] - norm[i - patch_side]
                grad_sums[idx] += math.sqrt(gx * gx + gy * gy)

    means = [sums[i] / max(counts[i], 1) for i in range(cells * cells)]
    grad_means = [grad_sums[i] / max(counts[i], 1) for i in range(cells * cells)]
    return means, grad_means


def descriptor_from_patch(vals: list[float], mode: str) -> tuple[str, float]:
    norm, std = normalized_patch(vals)
    bits: list[str] = []

    if mode in {"random", "context"}:
        bits.extend("1" if norm[a] >= norm[b] else "0" for a, b in DESCRIPTOR_PAIRS)
        return bits_to_hex(bits), std

    if mode not in {"hybrid", "profile"}:
        raise ValueError(f"unknown descriptor mode: {mode}")

    if mode == "hybrid":
        bits.extend("1" if norm[a] >= norm[b] else "0" for a, b in HYBRID_RANDOM_PAIRS)

    cell_means, cell_grads = patch_cell_stats(norm)
    for a, b in CELL_PAIRS:
        bits.append("1" if cell_means[a] >= cell_means[b] else "0")
    for a, b in CELL_PAIRS[:48]:
        bits.append("1" if cell_grads[a] >= cell_grads[b] else "0")

    center = cell_means[12]
    ring = [cell_means[i] for i in range(25) if i != 12]
    ring_mean = sum(ring) / len(ring)
    grad_center = cell_grads[12]
    grad_ring = [cell_grads[i] for i in range(25) if i != 12]
    grad_ring_mean = sum(grad_ring) / len(grad_ring)
    bits.extend([
        "1" if center >= ring_mean else "0",
        "1" if grad_center >= grad_ring_mean else "0",
    ])

    target_bits = 256
    if len(bits) < target_bits:
        fill_pairs = DESCRIPTOR_PAIRS if mode == "profile" else DESCRIPTOR_PAIRS[128:]
        for a, b in fill_pairs:
            bits.append("1" if norm[a] >= norm[b] else "0")
            if len(bits) >= target_bits:
                break

    return bits_to_hex(bits[:target_bits]), std


def axial_angle_delta(a: float, b: float) -> float:
    delta = abs(angle_diff(a, b))
    if delta > math.pi / 2.0:
        delta = math.pi - delta
    return delta


def context_bits_for_angle(features: list[Feature], index: int, base_angle: float) -> list[str]:
    feature = features[index]
    occupancy = [0] * 24
    strong = [0] * 24
    orient = [0] * 16

    neighbors = []
    for other_idx, other in enumerate(features):
        if other_idx == index:
            continue
        dx = other.x - feature.x
        dy = other.y - feature.y
        distance = math.hypot(dx, dy)
        if distance < 4.0 or distance > 40.0:
            continue
        neighbors.append((distance, dx, dy, other))
    neighbors.sort(key=lambda item: item[0])

    for distance, dx, dy, other in neighbors[:10]:
        if distance <= 13.0:
            ring = 0
        elif distance <= 26.0:
            ring = 1
        else:
            ring = 2

        theta = (math.atan2(dy, dx) - base_angle) % (2.0 * math.pi)
        sector = min(7, int(theta * 8.0 / (2.0 * math.pi)))
        occupancy[ring * 8 + sector] = 1
        if other.response >= feature.response * 0.75:
            strong[ring * 8 + sector] = 1

        delta = axial_angle_delta(other.angle, feature.angle)
        orient_bin = min(3, int(delta * 4.0 / (math.pi / 2.0)))
        orient[(ring % 2) * 8 + sector] = max(orient[(ring % 2) * 8 + sector], orient_bin + 1)

    bits = ["1" if value else "0" for value in occupancy]
    bits.extend("1" if value else "0" for value in strong)
    for value in orient:
        bits.append("1" if value & 0x1 else "0")
        bits.append("1" if value & 0x2 else "0")

    return bits[:80]


def append_context_descriptors(features: list[Feature]) -> None:
    for index, feature in enumerate(features):
        bits_a = context_bits_for_angle(features, index, feature.angle)
        bits_b = context_bits_for_angle(features, index, feature.angle + math.pi)
        context_hex = min(bits_to_hex(bits_a), bits_to_hex(bits_b))
        feature.descriptor += context_hex
        feature.descriptor_ones, feature.descriptor_balance = descriptor_stats_hex(feature.descriptor)


def canonical_descriptor(
    width: int,
    height: int,
    pixels: list[int],
    x: int,
    y: int,
    angle: float,
    mode: str,
) -> tuple[str, int, float, float]:
    # Ridge orientation is axial: theta and theta + pi represent the same ridge
    # direction. Canonicalizing the two descriptors avoids a 180-degree flip
    # changing the descriptor identity.
    patch_a = sample_oriented_patch(width, height, pixels, x, y, angle)
    patch_b = sample_oriented_patch(width, height, pixels, x, y, angle + math.pi)
    desc_a, std_a = descriptor_from_patch(patch_a, mode)
    desc_b, std_b = descriptor_from_patch(patch_b, mode)
    if desc_a <= desc_b:
        ones, balance = descriptor_stats_hex(desc_a)
        return desc_a, ones, balance, std_a
    ones, balance = descriptor_stats_hex(desc_b)
    return desc_b, ones, balance, std_b


def draw_features(width: int, height: int, base: list[int], features: list[Feature]) -> list[int]:
    out = base[:]
    for f in features:
        for dy in range(-1, 2):
            yy = f.y + dy
            if 0 <= yy < height:
                out[yy * width + f.x] = 255
        for dx in range(-1, 2):
            xx = f.x + dx
            if 0 <= xx < width:
                out[f.y * width + xx] = 255

        length = 5
        ex = int(round(f.x + math.cos(f.angle) * length))
        ey = int(round(f.y + math.sin(f.angle) * length))
        steps = max(abs(ex - f.x), abs(ey - f.y), 1)
        for s in range(steps + 1):
            x = int(round(f.x + (ex - f.x) * s / steps))
            y = int(round(f.y + (ey - f.y) * s / steps))
            if 0 <= x < width and 0 <= y < height:
                out[y * width + x] = 0
    return out


def extract_features(
    width: int,
    height: int,
    pixels: list[int],
    max_features: int,
    min_response_pct: float,
    min_coherence: float,
    border: int,
    descriptor_mode: str,
    foreground_enabled: bool = True,
    foreground_radius: int = 7,
    foreground_low_stddev: float = 5.0,
    foreground_high_stddev: float = 12.0,
    foreground_smooth_radius: int = 2,
    min_foreground_center: float = 0.15,
    min_foreground_support: float = 0.25,
) -> tuple[list[Feature], dict[str, tuple[int, int, list[int]]]]:
    foreground = (
        prep.foreground_confidence(
            width,
            height,
            pixels,
            foreground_radius,
            foreground_low_stddev,
            foreground_high_stddev,
            foreground_smooth_radius,
        )
        if foreground_enabled
        else [1.0] * (width * height)
    )
    normalized_source = prep.local_standardize(width, height, pixels)
    gabor_source = prep.gabor_bank(width, height, pixels)
    normalized = prep.apply_confidence(normalized_source, foreground)
    gabor = prep.apply_confidence(gabor_source, foreground)
    orientations, coherence = prep.orientation_and_coherence(width, height, normalized_source)
    response = sobel_magnitude(width, height, gabor_source)
    candidates = nonmax_keypoints(
        width,
        height,
        response,
        coherence,
        border,
        max_features,
        min_response_pct,
        min_coherence,
        foreground,
        foreground_enabled,
        min_foreground_center,
        min_foreground_support,
    )

    features: list[Feature] = []
    for x, y, score in candidates:
        i = y * width + x
        angle = orientations[i]
        descriptor, descriptor_ones, descriptor_balance, patch_std = canonical_descriptor(
            width,
            height,
            gabor_source,
            x,
            y,
            angle,
            descriptor_mode,
        )
        spectral = spectral_descriptor_from_patch(sample_oriented_patch(width, height, gabor_source, x, y, angle))
        features.append(
            Feature(
                x=x,
                y=y,
                angle=angle,
                response=score,
                coherence=coherence[i],
                descriptor=descriptor,
                descriptor_ones=descriptor_ones,
                descriptor_balance=descriptor_balance,
                patch_std=patch_std,
                spectral=spectral,
            )
        )

    if descriptor_mode == "context":
        append_context_descriptors(features)

    maps = {
        "foreground": (width, height, [prep.clamp(value * 255.0) for value in foreground]),
        "normalized": (width, height, normalized),
        "gabor": (width, height, gabor),
        "orientation": (width, height, prep.orientation_to_gray(orientations)),
        "coherence": (width, height, prep.coherence_to_gray(coherence)),
        "response": (width, height, prep.stretch([prep.clamp(v) for v in response], 1.0, 99.0)),
        "features": (width, height, draw_features(width, height, gabor_source, features)),
    }
    return features, maps


def write_features(path: Path, features: list[Feature], descriptor_mode: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "x",
            "y",
            "angle_deg",
            "response",
            "coherence",
            "descriptor_ones",
            "descriptor_balance",
            "patch_std",
            "spectral",
            "descriptor_mode",
            "descriptor_hex",
        ])
        for f in features:
            writer.writerow([
                f.x,
                f.y,
                f"{math.degrees(f.angle):.2f}",
                f"{f.response:.3f}",
                f"{f.coherence:.4f}",
                f.descriptor_ones,
                f"{f.descriptor_balance:.4f}",
                f"{f.patch_std:.3f}",
                spectral_to_text(f.spectral),
                descriptor_mode,
                f.descriptor,
            ])


def write_feature_outputs(
    input_path: Path,
    output_dir: Path,
    width: int,
    height: int,
    max_features: int,
    min_response_pct: float,
    min_coherence: float,
    border: int,
    descriptor_mode: str,
) -> CorpusFrame:
    img_width, img_height, pixels = prep.load_image(input_path, width, height)
    stem_dir = output_dir / input_path.stem
    features, maps = extract_features(
        img_width,
        img_height,
        pixels,
        max_features,
        min_response_pct,
        min_coherence,
        border,
        descriptor_mode,
    )
    for name, (out_w, out_h, out_pixels) in maps.items():
        prep.write_pgm(stem_dir / f"{name}.pgm", out_w, out_h, out_pixels)
    write_features(stem_dir / "features.csv", features, descriptor_mode)
    return CorpusFrame(input_path, stem_dir, features)


def hamming_hex(a: str, b: str) -> int:
    n = min(len(a), len(b))
    dist = 0
    for i in range(n):
        dist += (int(a[i], 16) ^ int(b[i], 16)).bit_count()
    dist += abs(len(a) - len(b)) * 4
    return dist


def load_feature_csv(path: Path) -> list[Feature]:
    out: list[Feature] = []
    with path.open("r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            descriptor = row["descriptor_hex"]
            descriptor_ones, descriptor_balance = descriptor_stats_hex(descriptor)
            out.append(
                Feature(
                    x=int(row["x"]),
                    y=int(row["y"]),
                    angle=math.radians(float(row["angle_deg"])),
                    response=float(row["response"]),
                    coherence=float(row["coherence"]),
                    descriptor=descriptor,
                    descriptor_ones=int(row.get("descriptor_ones") or descriptor_ones),
                    descriptor_balance=float(row.get("descriptor_balance") or descriptor_balance),
                    patch_std=float(row.get("patch_std") or 0.0),
                    spectral=spectral_from_text(row.get("spectral", "")),
                )
            )
    return out


def ranked_best_matches(
    a: list[Feature],
    b: list[Feature],
    max_distance: int,
    ratio: float,
    spectral_weight: float = 0.0,
    spectral_max_distance: float = 9999.0,
) -> list[tuple[float, int, int]]:
    ranked = []
    for i, fa in enumerate(a):
        best_j = -1
        best_d = 10.0**9
        second_d = 10.0**9
        for j, fb in enumerate(b):
            hamming = hamming_hex(fa.descriptor, fb.descriptor)
            spectral = spectral_distance(fa.spectral, fb.spectral)
            if spectral > spectral_max_distance:
                continue
            d = hamming + spectral_weight * spectral
            if d < best_d:
                second_d = best_d
                best_d = d
                best_j = j
            elif d < second_d:
                second_d = d
        # A small ratio test keeps repeated ridge texture from matching
        # everything to everything.
        if best_j >= 0 and best_d <= max_distance and best_d <= second_d * ratio:
            ranked.append((best_d, i, best_j))
    ranked.sort()
    return ranked


def match_features(
    a: list[Feature],
    b: list[Feature],
    max_distance: int,
    ratio: float = 0.9,
    mutual: bool = False,
    spectral_weight: float = 0.0,
    spectral_max_distance: float = 9999.0,
) -> list[tuple[int, int, float]]:
    matches = []
    used_b: set[int] = set()
    ranked = ranked_best_matches(a, b, max_distance, ratio, spectral_weight, spectral_max_distance)
    if mutual:
        reverse = {
            j: i
            for _, j, i in ranked_best_matches(b, a, max_distance, ratio, spectral_weight, spectral_max_distance)
        }
        ranked = [(d, i, j) for d, i, j in ranked if reverse.get(j) == i]

    ranked.sort()
    for d, i, j in ranked:
        if j not in used_b:
            used_b.add(j)
            matches.append((i, j, d))
    return matches


def angle_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return d


def transform_point(x: float, y: float, angle: float, tx: float, ty: float) -> tuple[float, float]:
    ca = math.cos(angle)
    sa = math.sin(angle)
    return x * ca - y * sa + tx, x * sa + y * ca + ty


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def ransac_similarity(
    a: list[Feature],
    b: list[Feature],
    matches: list[tuple[int, int, float]],
    max_error: float = 8.0,
) -> tuple[float, float, float, list[tuple[int, int, float]]]:
    if not matches:
        return 0.0, 0.0, 0.0, []

    best_angle = 0.0
    best_tx = 0.0
    best_ty = 0.0
    best_inliers: list[tuple[int, int, float]] = []

    hypotheses: list[tuple[float, float, float]] = []

    # Single-match hypotheses use the local orientation delta. Because ridge
    # orientation is axial, test both theta and theta + pi.
    for i, j, _ in matches:
        for extra in (0.0, math.pi):
            angle = angle_diff(b[j].angle, a[i].angle + extra)
            tx, ty = transform_point(a[i].x, a[i].y, angle, 0.0, 0.0)
            hypotheses.append((angle, b[j].x - tx, b[j].y - ty))

    # Pair hypotheses estimate rotation from relative feature positions.
    for m1 in range(len(matches)):
        i1, j1, _ = matches[m1]
        for m2 in range(m1 + 1, len(matches)):
            i2, j2, _ = matches[m2]
            avx = a[i2].x - a[i1].x
            avy = a[i2].y - a[i1].y
            bvx = b[j2].x - b[j1].x
            bvy = b[j2].y - b[j1].y
            if avx * avx + avy * avy < 36 or bvx * bvx + bvy * bvy < 36:
                continue
            angle_a = math.atan2(avy, avx)
            angle_b = math.atan2(bvy, bvx)
            angle = angle_diff(angle_b, angle_a)
            x1, y1 = transform_point(a[i1].x, a[i1].y, angle, 0.0, 0.0)
            hypotheses.append((angle, b[j1].x - x1, b[j1].y - y1))

    for angle, tx, ty in hypotheses:
        inliers = []
        for i, j, d in matches:
            x, y = transform_point(a[i].x, a[i].y, angle, tx, ty)
            err = math.hypot(x - b[j].x, y - b[j].y)
            if err <= max_error:
                inliers.append((i, j, d))
        if len(inliers) > len(best_inliers):
            best_angle, best_tx, best_ty, best_inliers = angle, tx, ty, inliers
        elif len(inliers) == len(best_inliers) and inliers:
            old_dist = sum(m[2] for m in best_inliers) if best_inliers else 10**9
            new_dist = sum(m[2] for m in inliers)
            if new_dist < old_dist:
                best_angle, best_tx, best_ty, best_inliers = angle, tx, ty, inliers

    return best_angle, best_tx, best_ty, best_inliers


def transform_residuals(
    a: list[Feature],
    b: list[Feature],
    matches: list[tuple[int, int, float]],
    angle: float,
    tx: float,
    ty: float,
) -> list[float]:
    residuals = []
    for i, j, _ in matches:
        x, y = transform_point(a[i].x, a[i].y, angle, tx, ty)
        residuals.append(math.hypot(x - b[j].x, y - b[j].y))
    return residuals


def overlap_ratio(
    width: int,
    height: int,
    angle: float,
    tx: float,
    ty: float,
    step: int = 4,
) -> float:
    total = 0
    inside = 0
    for y in range(0, height, step):
        for x in range(0, width, step):
            total += 1
            gx, gy = transform_point(x + 0.5, y + 0.5, angle, tx, ty)
            if 0.0 <= gx < width and 0.0 <= gy < height:
                inside += 1
    return inside / total if total else 0.0


def transformed_axial_delta(a_angle: float, transform_angle: float, b_angle: float) -> float:
    return axial_angle_delta(a_angle + transform_angle, b_angle)


def neighbor_consistency(
    a: list[Feature],
    b: list[Feature],
    inliers: list[tuple[int, int, float]],
    angle: float,
    tx: float,
    ty: float,
    radius: float = 28.0,
    position_tolerance: float = 7.0,
    angle_tolerance: float = math.radians(35.0),
) -> tuple[float, int, int]:
    if not inliers:
        return 0.0, 0, 0

    total = 0
    consistent = 0
    radius2 = radius * radius
    pos_tol2 = position_tolerance * position_tolerance

    for i, _, _ in inliers:
        base = a[i]
        for ni, neighbor in enumerate(a):
            if ni == i:
                continue
            dx = neighbor.x - base.x
            dy = neighbor.y - base.y
            if dx * dx + dy * dy > radius2:
                continue

            total += 1
            nx, ny = transform_point(neighbor.x, neighbor.y, angle, tx, ty)
            found = False
            for gallery_feature in b:
                gdx = gallery_feature.x - nx
                gdy = gallery_feature.y - ny
                if gdx * gdx + gdy * gdy > pos_tol2:
                    continue
                if transformed_axial_delta(neighbor.angle, angle, gallery_feature.angle) <= angle_tolerance:
                    found = True
                    break
            if found:
                consistent += 1

    return (consistent / total if total else 0.0), consistent, total


def geometric_diagnostics(
    a: list[Feature],
    b: list[Feature],
    inliers: list[tuple[int, int, float]],
    angle: float,
    tx: float,
    ty: float,
    avg_inlier_hamming: float,
    ransac_error: float,
) -> dict[str, float | int]:
    residuals = transform_residuals(a, b, inliers, angle, tx, ty)
    residual_rms = math.sqrt(sum(r * r for r in residuals) / len(residuals)) if residuals else 0.0
    residual_max = max(residuals) if residuals else 0.0
    overlap = overlap_ratio(WIDTH, HEIGHT, angle, tx, ty)
    neighbor_ratio, neighbor_hits, neighbor_total = neighbor_consistency(a, b, inliers, angle, tx, ty)

    inlier_term = clamp01(len(inliers) / 6.0)
    hamming_term = clamp01(1.0 - avg_inlier_hamming / 48.0) if inliers else 0.0
    residual_term = clamp01(1.0 - residual_rms / max(ransac_error, 1.0)) if inliers else 0.0
    geometry_score = 100.0 * (
        0.25 * inlier_term
        + 0.20 * hamming_term
        + 0.20 * residual_term
        + 0.20 * overlap
        + 0.15 * neighbor_ratio
    )

    return {
        "residual_rms": residual_rms,
        "residual_max": residual_max,
        "overlap_ratio": overlap,
        "neighbor_consistency": neighbor_ratio,
        "neighbor_hits": neighbor_hits,
        "neighbor_total": neighbor_total,
        "geometry_score": geometry_score,
    }


def discover_corpus_inputs(inputs: list[Path]) -> list[Path]:
    if not inputs:
        return []

    out: list[Path] = []
    seen: set[Path] = set()
    raw_patterns = [
        "sample-*.raw",
        "frame-*.raw",
        "slide-*.raw",
        "rearm-*.raw",
        "*.raw",
    ]
    pgm_patterns = [
        "sample-*.pgm",
        "frame-*.pgm",
        "slide-*.pgm",
        "rearm-*.pgm",
    ]

    for input_path in inputs:
        if input_path.is_dir():
            raw_paths = []
            pgm_paths = []
            for pattern in raw_patterns:
                raw_paths.extend(sorted(input_path.glob(pattern)))
            for pattern in pgm_patterns:
                pgm_paths.extend(sorted(input_path.glob(pattern)))
            raw_stems = {path.stem for path in raw_paths}
            paths = raw_paths + [path for path in pgm_paths if path.stem not in raw_stems]
        else:
            paths = [input_path]

        for path in paths:
            resolved = path.resolve()
            if resolved not in seen and path.suffix.lower() in {".raw", ".pgm"}:
                seen.add(resolved)
                out.append(path)

    return out


def avg_distance(matches: list[tuple[int, int, float]]) -> float:
    return sum(m[2] for m in matches) / len(matches) if matches else 0.0


def accepts_match(
    inliers: int,
    avg_inlier: float,
    accept_rule: str,
    accept_min_inliers: int,
    accept_max_hamming: float,
    accept_mid_hamming: float,
    accept_low_hamming: float,
    accept_strict_inliers: int,
) -> bool:
    if inliers <= 0:
        return False
    if accept_rule == "simple":
        return inliers >= accept_min_inliers and avg_inlier <= accept_max_hamming
    if accept_rule == "strict":
        return inliers >= accept_strict_inliers and avg_inlier <= accept_max_hamming
    if accept_rule == "composite":
        return (
            (inliers >= accept_strict_inliers and avg_inlier <= accept_max_hamming)
            or (inliers >= 4 and avg_inlier <= accept_mid_hamming)
            or (inliers >= 3 and avg_inlier <= accept_low_hamming)
        )
    raise ValueError(f"unknown accept rule: {accept_rule}")


def match_row(
    probe_name: str,
    gallery_name: str,
    probe: list[Feature],
    gallery: list[Feature],
    gallery_frequencies: list[DescriptorFrequency] | None,
    max_distance: int,
    ratio: float,
    mutual: bool,
    ransac_error: float,
    accept_rule: str,
    accept_min_inliers: int,
    accept_max_hamming: float,
    accept_mid_hamming: float,
    accept_low_hamming: float,
    accept_strict_inliers: int,
    freq_filter: bool,
    freq_max_close_frames: int,
    accept_min_weighted_inliers: float,
    spectral_weight: float = 0.0,
    spectral_max_distance: float = 9999.0,
) -> dict[str, str]:
    if gallery_frequencies is None:
        gallery_frequencies = [
            DescriptorFrequency(close_count=0, close_frame_count=0, weight=1.0)
            for _ in gallery
        ]

    filtered_gallery = gallery
    filtered_frequencies = gallery_frequencies
    if freq_filter:
        kept = [
            (feature, frequency)
            for feature, frequency in zip(gallery, gallery_frequencies)
            if frequency.close_frame_count <= freq_max_close_frames
        ]
        filtered_gallery = [feature for feature, _ in kept]
        filtered_frequencies = [frequency for _, frequency in kept]

    matches = match_features(
        probe,
        filtered_gallery,
        max_distance,
        ratio,
        mutual,
        spectral_weight,
        spectral_max_distance,
    )
    angle, tx, ty, inliers = ransac_similarity(probe, filtered_gallery, matches, ransac_error)
    avg_match = avg_distance(matches)
    avg_inlier = avg_distance(inliers)
    avg_inlier_spectral = (
        sum(spectral_distance(probe[i].spectral, filtered_gallery[j].spectral) for i, j, _ in inliers) / len(inliers)
        if inliers else 0.0
    )
    geometry = geometric_diagnostics(
        probe,
        filtered_gallery,
        inliers,
        angle,
        tx,
        ty,
        avg_inlier,
        ransac_error,
    )
    weighted_inliers = sum(filtered_frequencies[j].weight for _, j, _ in inliers)
    generic_inliers = sum(
        1 for _, j, _ in inliers
        if filtered_frequencies[j].close_frame_count > freq_max_close_frames
    )
    avg_inlier_weight = weighted_inliers / len(inliers) if inliers else 0.0
    accepted = accepts_match(
        len(inliers),
        avg_inlier,
        accept_rule,
        accept_min_inliers,
        accept_max_hamming,
        accept_mid_hamming,
        accept_low_hamming,
        accept_strict_inliers,
    ) and weighted_inliers >= accept_min_weighted_inliers
    score = len(inliers) * 100.0 - avg_inlier
    return {
        "probe": probe_name,
        "gallery": gallery_name,
        "probe_features": str(len(probe)),
        "gallery_features": str(len(gallery)),
        "gallery_features_used": str(len(filtered_gallery)),
        "matches": str(len(matches)),
        "avg_hamming": f"{avg_match:.2f}" if matches else "",
        "ransac_inliers": str(len(inliers)),
        "avg_inlier_hamming": f"{avg_inlier:.2f}" if inliers else "",
        "avg_inlier_spectral": f"{avg_inlier_spectral:.4f}" if inliers else "",
        "weighted_inliers": f"{weighted_inliers:.3f}",
        "avg_inlier_weight": f"{avg_inlier_weight:.3f}",
        "generic_inliers": str(generic_inliers),
        "residual_rms": f"{geometry['residual_rms']:.2f}" if inliers else "",
        "residual_max": f"{geometry['residual_max']:.2f}" if inliers else "",
        "overlap_ratio": f"{geometry['overlap_ratio']:.3f}" if inliers else "",
        "neighbor_consistency": f"{geometry['neighbor_consistency']:.3f}" if inliers else "",
        "neighbor_hits": str(geometry["neighbor_hits"]) if inliers else "",
        "neighbor_total": str(geometry["neighbor_total"]) if inliers else "",
        "geometry_score": f"{geometry['geometry_score']:.2f}" if inliers else "0.00",
        "angle_deg": f"{math.degrees(angle):.2f}" if inliers else "",
        "tx": f"{tx:.2f}" if inliers else "",
        "ty": f"{ty:.2f}" if inliers else "",
        "accepted": "yes" if accepted else "no",
        "accept_rule": accept_rule,
        "score": f"{score:.2f}" if inliers else "0.00",
    }


def match_row_sort_key(row: dict[str, str]) -> tuple[int, int, float, int, float]:
    accepted = 1 if row["accepted"] == "yes" else 0
    inliers = int(row["ransac_inliers"])
    avg_inlier = float(row["avg_inlier_hamming"] or "9999")
    matches = int(row["matches"])
    score = float(row["score"])
    return accepted, inliers, -avg_inlier, matches, score


def load_gallery_frames(corpus_dir: Path, allowed_names: set[str] | None = None) -> list[GalleryFrame]:
    frames_dir = corpus_dir / "frames"
    csv_paths = sorted(frames_dir.glob("*/features.csv")) if frames_dir.is_dir() else []
    if not csv_paths:
        csv_paths = sorted(corpus_dir.glob("*/features.csv"))

    galleries = []
    for csv_path in csv_paths:
        name = csv_path.parent.name
        if allowed_names is not None and name not in allowed_names:
            continue
        galleries.append(GalleryFrame(name, csv_path, load_feature_csv(csv_path)))
    return galleries


def load_template_names(path: Path) -> set[str]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        if "frame" not in (reader.fieldnames or []):
            raise ValueError(f"{path} does not contain a frame column")
        return {row["frame"] for row in reader if row.get("selected", "yes") == "yes"}


def descriptor_weight(close_frame_count: int) -> float:
    return 1.0 / math.log2(close_frame_count + 2.0)


def compute_descriptor_frequencies(
    galleries: list[GalleryFrame],
    close_distance: int,
) -> dict[tuple[str, int], DescriptorFrequency]:
    all_features: list[tuple[str, int, Feature]] = []
    for gallery in galleries:
        for idx, feature in enumerate(gallery.features):
            all_features.append((gallery.name, idx, feature))

    out: dict[tuple[str, int], DescriptorFrequency] = {}
    for image, index, feature in all_features:
        close_frames: set[str] = set()
        close_count = 0
        for other_image, other_index, other in all_features:
            if image == other_image and index == other_index:
                continue
            if other_image != image and hamming_hex(feature.descriptor, other.descriptor) <= close_distance:
                close_count += 1
                close_frames.add(other_image)
        close_frame_count = len(close_frames)
        out[(image, index)] = DescriptorFrequency(
            close_count=close_count,
            close_frame_count=close_frame_count,
            weight=descriptor_weight(close_frame_count),
        )
    return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct / 100.0))))
    return ordered[idx]


def run_descriptor_audit(args: argparse.Namespace) -> int:
    galleries = load_gallery_frames(args.corpus_dir)
    if not galleries:
        print(f"no corpus frame feature CSVs found under {args.corpus_dir}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    all_features: list[tuple[str, int, Feature]] = []
    for gallery in galleries:
        for idx, feature in enumerate(gallery.features):
            all_features.append((gallery.name, idx, feature))

    for image, index, feature in all_features:
        close_frames: set[str] = set()
        close_count = 0
        nearest_distance = 9999
        nearest_image = ""
        nearest_index = -1
        for other_image, other_index, other in all_features:
            if image == other_image and index == other_index:
                continue
            distance = hamming_hex(feature.descriptor, other.descriptor)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_image = other_image
                nearest_index = other_index
            if other_image != image and distance <= args.close_distance:
                close_count += 1
                close_frames.add(other_image)

        patch_std_low = feature.patch_std > 0.0 and feature.patch_std < args.min_patch_std
        generic = (
            feature.descriptor_balance < args.min_balance
            or patch_std_low
            or len(close_frames) >= args.max_close_frames
        )
        rows.append({
            "image": image,
            "feature_index": str(index),
            "x": str(feature.x),
            "y": str(feature.y),
            "descriptor_ones": str(feature.descriptor_ones),
            "descriptor_balance": f"{feature.descriptor_balance:.4f}",
            "patch_std": f"{feature.patch_std:.3f}",
            "nearest_distance": str(nearest_distance),
            "nearest_image": nearest_image,
            "nearest_feature_index": str(nearest_index),
            "close_count": str(close_count),
            "close_frame_count": str(len(close_frames)),
            "generic": "yes" if generic else "no",
        })

    audit_csv = args.output_dir / "descriptor-audit.csv"
    with audit_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "image",
            "feature_index",
            "x",
            "y",
            "descriptor_ones",
            "descriptor_balance",
            "patch_std",
            "nearest_distance",
            "nearest_image",
            "nearest_feature_index",
            "close_count",
            "close_frame_count",
            "generic",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["generic"] != "yes", -int(r["close_frame_count"]), int(r["nearest_distance"]))))

    balances = [feature.descriptor_balance for _, _, feature in all_features]
    patch_stds = [feature.patch_std for _, _, feature in all_features if feature.patch_std > 0]
    nearest = [float(row["nearest_distance"]) for row in rows if row["nearest_distance"] != "9999"]
    generic_count = sum(row["generic"] == "yes" for row in rows)
    report = args.output_dir / "descriptor-report.txt"
    with report.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 descriptor audit\n")
        fp.write("=======================\n\n")
        fp.write(f"frames: {len(galleries)}\n")
        fp.write(f"features: {len(all_features)}\n")
        fp.write(f"close_distance: {args.close_distance}\n")
        fp.write(f"min_balance: {args.min_balance:.3f}\n")
        fp.write(f"min_patch_std: {args.min_patch_std:.3f}\n")
        fp.write(f"max_close_frames: {args.max_close_frames}\n")
        fp.write(f"generic_features: {generic_count}\n\n")
        fp.write(
            "descriptor_balance p05/p50/p95: "
            f"{percentile(balances, 5):.3f} {percentile(balances, 50):.3f} {percentile(balances, 95):.3f}\n"
        )
        if patch_stds:
            fp.write(
                "patch_std p05/p50/p95: "
                f"{percentile(patch_stds, 5):.3f} {percentile(patch_stds, 50):.3f} {percentile(patch_stds, 95):.3f}\n"
            )
        fp.write(
            "nearest_distance p05/p50/p95: "
            f"{percentile(nearest, 5):.1f} {percentile(nearest, 50):.1f} {percentile(nearest, 95):.1f}\n\n"
        )
        fp.write("most_generic_features:\n")
        for row in sorted(rows, key=lambda r: (-int(r["close_frame_count"]), int(r["nearest_distance"])))[:20]:
            fp.write(
                f"- {row['image']}:{row['feature_index']} "
                f"balance={row['descriptor_balance']} patch_std={row['patch_std']} "
                f"nearest={row['nearest_distance']} close_frames={row['close_frame_count']} "
                f"generic={row['generic']}\n"
            )

    print(f"descriptor audit complete: {args.output_dir}")
    print(f"wrote {audit_csv}")
    print(f"wrote {report}")
    return 0


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def feature_spatial_bin(feature: Feature, x_bins: int, y_bins: int) -> tuple[int, int]:
    bx = min(x_bins - 1, max(0, feature.x * x_bins // WIDTH))
    by = min(y_bins - 1, max(0, feature.y * y_bins // HEIGHT))
    return bx, by


def feature_orientation_bin(feature: Feature, bins: int) -> int:
    angle = feature.angle % math.pi
    return min(bins - 1, int(angle * bins / math.pi))


def template_candidate(
    gallery: GalleryFrame,
    score: float,
    strong_pairs: int,
    spatial_x_bins: int,
    spatial_y_bins: int,
    orientation_bins: int,
    combined_orientation_bins: int,
) -> TemplateCandidate:
    spatial_bins = set()
    orient_bins = set()
    combined_bins = set()
    for feature in gallery.features:
        sx, sy = feature_spatial_bin(feature, spatial_x_bins, spatial_y_bins)
        ob = feature_orientation_bin(feature, orientation_bins)
        cb = feature_orientation_bin(feature, combined_orientation_bins)
        spatial_bins.add((sx, sy))
        orient_bins.add(ob)
        combined_bins.add((sx, sy, cb))
    return TemplateCandidate(
        name=gallery.name,
        score=score,
        strong_pairs=strong_pairs,
        feature_count=len(gallery.features),
        spatial_bins=spatial_bins,
        orientation_bins=orient_bins,
        combined_bins=combined_bins,
    )


def row_similarity(row: dict[str, str] | None) -> tuple[int, float]:
    if not row:
        return 0, 9999.0
    return int(row["ransac_inliers"] or 0), float(row["avg_inlier_hamming"] or "9999")


def duplicate_of_selected(
    name: str,
    selected: list[str],
    pair_rows: dict[tuple[str, str], dict[str, str]],
    duplicate_inliers: int,
    duplicate_hamming: float,
) -> str:
    for existing in selected:
        inliers, avg_hamming = row_similarity(pair_rows.get(pair_key(name, existing)))
        if inliers >= duplicate_inliers and avg_hamming <= duplicate_hamming:
            return existing
    return ""


def select_support_template(
    candidates: list[TemplateCandidate],
    pair_rows: dict[tuple[str, str], dict[str, str]],
    max_subtemplates: int,
    min_score: float,
    duplicate_inliers: int,
    duplicate_hamming: float,
) -> tuple[list[str], dict[str, str]]:
    selected: list[str] = []
    duplicate_map: dict[str, str] = {}
    ranked = sorted(
        candidates,
        key=lambda c: (c.score, c.strong_pairs, c.feature_count),
        reverse=True,
    )
    for candidate in ranked:
        duplicate_of = duplicate_of_selected(
            candidate.name,
            selected,
            pair_rows,
            duplicate_inliers,
            duplicate_hamming,
        )
        duplicate_map[candidate.name] = duplicate_of
        if (
            not duplicate_of
            and candidate.score >= min_score
            and len(selected) < max_subtemplates
        ):
            selected.append(candidate.name)
    return selected, duplicate_map


def select_diverse_template(
    candidates: list[TemplateCandidate],
    pair_rows: dict[tuple[str, str], dict[str, str]],
    max_subtemplates: int,
    min_score: float,
    duplicate_inliers: int,
    duplicate_hamming: float,
    support_weight: float,
    spatial_weight: float,
    orientation_weight: float,
    combined_weight: float,
) -> tuple[list[str], dict[str, str]]:
    selected: list[str] = []
    duplicate_map: dict[str, str] = {}
    remaining = {candidate.name: candidate for candidate in candidates}
    max_score = max((candidate.score for candidate in candidates), default=1.0)
    max_score = max(max_score, 1.0)
    covered_spatial: set[tuple[int, int]] = set()
    covered_orientation: set[int] = set()
    covered_combined: set[tuple[int, int, int]] = set()

    while remaining and len(selected) < max_subtemplates:
        best_name = ""
        best_value = -1.0
        best_duplicate = ""
        for candidate in remaining.values():
            duplicate_of = duplicate_of_selected(
                candidate.name,
                selected,
                pair_rows,
                duplicate_inliers,
                duplicate_hamming,
            )
            duplicate_map[candidate.name] = duplicate_of
            if duplicate_of or candidate.score < min_score:
                continue

            new_spatial = len(candidate.spatial_bins - covered_spatial)
            new_orientation = len(candidate.orientation_bins - covered_orientation)
            new_combined = len(candidate.combined_bins - covered_combined)
            support_value = candidate.score / max_score
            diversity_value = (
                support_value * support_weight
                + new_spatial * spatial_weight
                + new_orientation * orientation_weight
                + new_combined * combined_weight
            )

            # Prefer supported frames when the diversity gain is tied, so the
            # chosen set remains grounded in verified pairwise evidence.
            tie_break = candidate.score / (max_score * 1000.0)
            value = diversity_value + tie_break
            if value > best_value:
                best_name = candidate.name
                best_value = value
                best_duplicate = duplicate_of

        if not best_name:
            break

        selected.append(best_name)
        chosen = remaining.pop(best_name)
        duplicate_map[best_name] = best_duplicate
        covered_spatial.update(chosen.spatial_bins)
        covered_orientation.update(chosen.orientation_bins)
        covered_combined.update(chosen.combined_bins)

    for name in remaining:
        duplicate_map.setdefault(
            name,
            duplicate_of_selected(
                name,
                selected,
                pair_rows,
                duplicate_inliers,
                duplicate_hamming,
            ),
        )
    return selected, duplicate_map


def run_template_build(args: argparse.Namespace) -> int:
    galleries = load_gallery_frames(args.corpus_dir)
    if not galleries:
        print(f"no corpus frame feature CSVs found under {args.corpus_dir}")
        return 1

    pairwise_path = args.corpus_dir / "pairwise.csv"
    if not pairwise_path.exists():
        print(f"no pairwise.csv found under {args.corpus_dir}")
        return 1

    frame_scores: dict[str, float] = {gallery.name: 0.0 for gallery in galleries}
    strong_counts: dict[str, int] = {gallery.name: 0 for gallery in galleries}
    pair_rows: dict[tuple[str, str], dict[str, str]] = {}
    with pairwise_path.open("r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            a = Path(row["probe"]).stem
            b = Path(row["gallery"]).stem
            inliers = int(row["ransac_inliers"] or 0)
            avg_hamming = float(row["avg_inlier_hamming"] or "9999")
            pair_rows[pair_key(a, b)] = row
            if inliers >= args.min_pair_inliers and avg_hamming <= args.max_pair_hamming:
                score = inliers * 100.0 - avg_hamming
                frame_scores[a] = frame_scores.get(a, 0.0) + score
                frame_scores[b] = frame_scores.get(b, 0.0) + score
                strong_counts[a] = strong_counts.get(a, 0) + 1
                strong_counts[b] = strong_counts.get(b, 0) + 1

    candidates = [
        template_candidate(
            gallery,
            frame_scores.get(gallery.name, 0.0),
            strong_counts.get(gallery.name, 0),
            args.spatial_x_bins,
            args.spatial_y_bins,
            args.orientation_bins,
            args.combined_orientation_bins,
        )
        for gallery in galleries
    ]

    if args.selection_mode == "support":
        selected, duplicate_map = select_support_template(
            candidates,
            pair_rows,
            args.max_subtemplates,
            args.min_score,
            args.duplicate_inliers,
            args.duplicate_hamming,
        )
    else:
        selected, duplicate_map = select_diverse_template(
            candidates,
            pair_rows,
            args.max_subtemplates,
            args.min_score,
            args.duplicate_inliers,
            args.duplicate_hamming,
            args.support_weight,
            args.spatial_weight,
            args.orientation_weight,
            args.combined_weight,
        )

    selected_set = set(selected)
    order = {name: index + 1 for index, name in enumerate(selected)}
    rows: list[dict[str, str]] = []
    for candidate in sorted(
        candidates,
        key=lambda c: (order.get(c.name, 9999), -c.score, -c.strong_pairs, c.name),
    ):
        rows.append({
            "frame": candidate.name,
            "selected": "yes" if candidate.name in selected_set else "no",
            "selection_order": str(order.get(candidate.name, "")),
            "score": f"{candidate.score:.2f}",
            "strong_pairs": str(candidate.strong_pairs),
            "features": str(candidate.feature_count),
            "spatial_bins": str(len(candidate.spatial_bins)),
            "orientation_bins": str(len(candidate.orientation_bins)),
            "combined_bins": str(len(candidate.combined_bins)),
            "duplicate_of": duplicate_map.get(candidate.name, ""),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    template_csv = args.output_dir / "template-frames.csv"
    with template_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "frame",
            "selected",
            "selection_order",
            "score",
            "strong_pairs",
            "features",
            "spatial_bins",
            "orientation_bins",
            "combined_bins",
            "duplicate_of",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    report = args.output_dir / "template-report.txt"
    with report.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 subtemplate selection report\n")
        fp.write("===================================\n\n")
        fp.write(f"corpus_dir: {args.corpus_dir}\n")
        fp.write(f"frames: {len(galleries)}\n")
        fp.write(f"selected: {len(selected)}\n")
        fp.write(f"selection_mode: {args.selection_mode}\n")
        fp.write(f"max_subtemplates: {args.max_subtemplates}\n")
        fp.write(f"min_score: {args.min_score:.2f}\n")
        fp.write(f"min_pair_inliers: {args.min_pair_inliers}\n")
        fp.write(f"max_pair_hamming: {args.max_pair_hamming:.2f}\n")
        fp.write(f"duplicate_inliers: {args.duplicate_inliers}\n")
        fp.write(f"duplicate_hamming: {args.duplicate_hamming:.2f}\n")
        fp.write(f"spatial_bins: {args.spatial_x_bins}x{args.spatial_y_bins}\n")
        fp.write(f"orientation_bins: {args.orientation_bins}\n")
        fp.write(f"combined_orientation_bins: {args.combined_orientation_bins}\n")
        fp.write(f"support_weight: {args.support_weight:.2f}\n")
        fp.write(f"spatial_weight: {args.spatial_weight:.2f}\n")
        fp.write(f"orientation_weight: {args.orientation_weight:.2f}\n")
        fp.write(f"combined_weight: {args.combined_weight:.2f}\n\n")
        fp.write("selected_frames:\n")
        for row in rows:
            if row["selected"] == "yes":
                fp.write(
                    f"- {row['selection_order']}. {row['frame']}: "
                    f"score={row['score']} strong_pairs={row['strong_pairs']} "
                    f"features={row['features']} spatial_bins={row['spatial_bins']} "
                    f"orientation_bins={row['orientation_bins']} "
                    f"combined_bins={row['combined_bins']}\n"
                )

    print(f"template build complete: {args.output_dir}")
    print(f"wrote {template_csv}")
    print(f"wrote {report}")
    return 0


def write_corpus_report(
    path: Path,
    frames: list[CorpusFrame],
    pair_rows: list[dict[str, str]],
    support_rows: list[dict[str, str]],
    cluster_rows: list[dict[str, str]],
    min_inliers: int,
    min_support: int,
) -> None:
    strong_pairs = [
        row for row in pair_rows
        if int(row["ransac_inliers"]) >= min_inliers
    ]
    supported_features = [
        row for row in support_rows
        if int(row["support_count"]) >= min_support
    ]
    with path.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 feature corpus report\n")
        fp.write("============================\n\n")
        fp.write(f"frames: {len(frames)}\n")
        fp.write(f"features: {sum(len(frame.features) for frame in frames)}\n")
        fp.write(f"pairs: {len(pair_rows)}\n")
        fp.write(f"pairs_with_at_least_{min_inliers}_inliers: {len(strong_pairs)}\n")
        fp.write(f"features_with_support_at_least_{min_support}: {len(supported_features)}\n")
        fp.write(f"clusters: {len(cluster_rows)}\n\n")

        fp.write("strongest_pairs:\n")
        for row in sorted(
            pair_rows,
            key=lambda r: (int(r["ransac_inliers"]), -float(r["avg_inlier_hamming"] or "9999")),
            reverse=True,
        )[:20]:
            fp.write(
                f"- {row['probe']} -> {row['gallery']}: "
                f"inliers={row['ransac_inliers']} matches={row['matches']} "
                f"avg_inlier_hamming={row['avg_inlier_hamming']} "
                f"angle_deg={row['angle_deg']} tx={row['tx']} ty={row['ty']}\n"
            )

        fp.write("\nlargest_clusters:\n")
        for row in sorted(cluster_rows, key=lambda r: int(r["size"]), reverse=True)[:20]:
            fp.write(
                f"- cluster={row['cluster_id']} size={row['size']} "
                f"images={row['image_count']} duplicate_images={row['duplicate_image_count']} "
                f"avg_hamming={row['avg_hamming']} "
                f"members={row['members']}\n"
            )


def can_merge_without_image_conflict(
    a_members: set[tuple[int, int]],
    b_members: set[tuple[int, int]],
) -> bool:
    a_images = {image_idx for image_idx, _ in a_members}
    b_images = {image_idx for image_idx, _ in b_members}
    return a_images.isdisjoint(b_images)


def run_corpus(args: argparse.Namespace) -> int:
    inputs = discover_corpus_inputs(args.inputs)
    if not inputs:
        print("no .raw or .pgm corpus images found")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames: list[CorpusFrame] = []
    for input_path in inputs:
        frame = write_feature_outputs(
            input_path,
            args.output_dir / "frames",
            args.width,
            args.height,
            args.max_features,
            args.min_response_pct,
            args.min_coherence,
            args.border,
            args.descriptor_mode,
        )
        frames.append(frame)
        print(f"{input_path}: features={len(frame.features)}", flush=True)

    pair_rows: list[dict[str, str]] = []
    candidate_edges: list[CorpusEdge] = []
    support_counts: dict[tuple[int, int], int] = {}
    support_distances: dict[tuple[int, int], list[int]] = {}
    support_images: dict[tuple[int, int], set[int]] = {}
    edge_distances: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = {}
    uf = UnionFind()
    cluster_members: dict[tuple[int, int], set[tuple[int, int]]] = {}

    for frame_idx, frame in enumerate(frames):
        for feature_idx in range(len(frame.features)):
            node = (frame_idx, feature_idx)
            uf.add(node)
            cluster_members[node] = {node}
            support_images[node] = set()
            support_distances[node] = []
            support_counts[node] = 0

    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            probe = frames[i]
            gallery = frames[j]
            matches = match_features(
                probe.features,
                gallery.features,
                args.max_distance,
                args.ratio,
                args.mutual,
            )
            angle, tx, ty, inliers = ransac_similarity(
                probe.features,
                gallery.features,
                matches,
                args.ransac_error,
            )

            avg_match = avg_distance(matches)
            avg_inlier = avg_distance(inliers)
            pair_index = len(pair_rows)
            pair_rows.append({
                "probe": probe.path.name,
                "gallery": gallery.path.name,
                "probe_features": str(len(probe.features)),
                "gallery_features": str(len(gallery.features)),
                "matches": str(len(matches)),
                "avg_hamming": f"{avg_match:.2f}",
                "ransac_inliers": str(len(inliers)),
                "avg_inlier_hamming": f"{avg_inlier:.2f}" if inliers else "",
                "angle_deg": f"{math.degrees(angle):.2f}" if inliers else "",
                "tx": f"{tx:.2f}" if inliers else "",
                "ty": f"{ty:.2f}" if inliers else "",
            })

            if (
                len(inliers) >= args.cluster_min_inliers
                and inliers
                and avg_inlier <= args.cluster_max_hamming
            ):
                for fi, fj, dist in inliers:
                    if dist <= args.edge_max_hamming:
                        candidate_edges.append(CorpusEdge((i, fi), (j, fj), dist, pair_index))

    accepted_edges: list[CorpusEdge] = []
    for edge in sorted(candidate_edges, key=lambda e: e.distance):
        ra = uf.find(edge.a)
        rb = uf.find(edge.b)
        if ra == rb:
            accepted_edges.append(edge)
            key = (edge.a, edge.b) if edge.a <= edge.b else (edge.b, edge.a)
            edge_distances.setdefault(key, []).append(edge.distance)
            continue

        members_a = cluster_members[ra]
        members_b = cluster_members[rb]
        if args.conflict_free_clusters and not can_merge_without_image_conflict(members_a, members_b):
            continue

        uf.union(ra, rb)
        new_root = uf.find(ra)
        old_root = rb if new_root == ra else ra
        cluster_members[new_root] = members_a | members_b
        if old_root in cluster_members and old_root != new_root:
            del cluster_members[old_root]

        accepted_edges.append(edge)
        key = (edge.a, edge.b) if edge.a <= edge.b else (edge.b, edge.a)
        edge_distances.setdefault(key, []).append(edge.distance)

    for edge in accepted_edges:
        ai, af = edge.a
        bi, bf = edge.b
        support_counts[edge.a] += 1
        support_counts[edge.b] += 1
        support_distances[edge.a].append(edge.distance)
        support_distances[edge.b].append(edge.distance)
        support_images[edge.a].add(bi)
        support_images[edge.b].add(ai)

    pair_csv = args.output_dir / "pairwise.csv"
    with pair_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "probe",
            "gallery",
            "probe_features",
            "gallery_features",
            "matches",
            "avg_hamming",
            "ransac_inliers",
            "avg_inlier_hamming",
            "angle_deg",
            "tx",
            "ty",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pair_rows)

    support_rows: list[dict[str, str]] = []
    for (frame_idx, feature_idx), count in sorted(
        support_counts.items(),
        key=lambda item: (item[1], len(support_images[item[0]]), -item[0][0], -item[0][1]),
        reverse=True,
    ):
        feature = frames[frame_idx].features[feature_idx]
        distances = support_distances[(frame_idx, feature_idx)]
        matched = sorted(support_images[(frame_idx, feature_idx)])
        support_rows.append({
            "image": frames[frame_idx].path.name,
            "feature_index": str(feature_idx),
            "x": str(feature.x),
            "y": str(feature.y),
            "angle_deg": f"{math.degrees(feature.angle):.2f}",
            "response": f"{feature.response:.3f}",
            "coherence": f"{feature.coherence:.4f}",
            "support_count": str(count),
            "matched_image_count": str(len(matched)),
            "avg_inlier_hamming": f"{avg_distance([(0, 0, d) for d in distances]):.2f}" if distances else "",
            "matched_images": ";".join(frames[idx].path.name for idx in matched),
        })

    support_csv = args.output_dir / "feature-support.csv"
    with support_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "image",
            "feature_index",
            "x",
            "y",
            "angle_deg",
            "response",
            "coherence",
            "support_count",
            "matched_image_count",
            "avg_inlier_hamming",
            "matched_images",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(support_rows)

    correlated_csv = args.output_dir / "correlated-features.csv"
    with correlated_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "image",
            "feature_index",
            "x",
            "y",
            "angle_deg",
            "response",
            "coherence",
            "support_count",
            "matched_image_count",
            "avg_inlier_hamming",
            "matched_images",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([
            row for row in support_rows
            if int(row["support_count"]) >= args.min_support
        ])

    clusters: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for node in uf.parent:
        clusters.setdefault(uf.find(node), []).append(node)

    edges_csv = args.output_dir / "cluster-edges.csv"
    with edges_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "a_image",
            "a_feature",
            "b_image",
            "b_feature",
            "hamming",
            "pair_probe",
            "pair_gallery",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for edge in accepted_edges:
            ai, af = edge.a
            bi, bf = edge.b
            pair = pair_rows[edge.pair_index]
            writer.writerow({
                "a_image": frames[ai].path.name,
                "a_feature": str(af),
                "b_image": frames[bi].path.name,
                "b_feature": str(bf),
                "hamming": str(edge.distance),
                "pair_probe": pair["probe"],
                "pair_gallery": pair["gallery"],
            })

    cluster_rows: list[dict[str, str]] = []
    cluster_id = 1
    for members in sorted(clusters.values(), key=len, reverse=True):
        if len(members) < 2:
            continue
        image_feature_counts: dict[int, int] = {}
        for image_idx, _ in members:
            image_feature_counts[image_idx] = image_feature_counts.get(image_idx, 0) + 1
        image_indices = sorted(image_feature_counts)
        distances = []
        member_set = set(members)
        for (a, b), edge_ds in edge_distances.items():
            if a in member_set and b in member_set:
                distances.extend(edge_ds)
        cluster_rows.append({
            "cluster_id": str(cluster_id),
            "size": str(len(members)),
            "image_count": str(len(image_indices)),
            "duplicate_image_count": str(sum(1 for count in image_feature_counts.values() if count > 1)),
            "max_features_per_image": str(max(image_feature_counts.values())),
            "avg_hamming": f"{avg_distance([(0, 0, d) for d in distances]):.2f}" if distances else "",
            "members": ";".join(
                f"{frames[image_idx].path.name}:{feature_idx}"
                for image_idx, feature_idx in sorted(members)
            ),
        })
        cluster_id += 1

    clusters_csv = args.output_dir / "clusters.csv"
    with clusters_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "cluster_id",
            "size",
            "image_count",
            "duplicate_image_count",
            "max_features_per_image",
            "avg_hamming",
            "members",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cluster_rows)

    write_corpus_report(
        args.output_dir / "corpus-report.txt",
        frames,
        pair_rows,
        support_rows,
        cluster_rows,
        args.min_inliers,
        args.min_support,
    )

    print(f"corpus complete: {args.output_dir}")
    print(f"wrote {pair_csv}")
    print(f"wrote {support_csv}")
    print(f"wrote {correlated_csv}")
    print(f"wrote {clusters_csv}")
    print(f"wrote {edges_csv}")
    return 0


def write_match_dir_report(
    path: Path,
    probe_count: int,
    gallery_count: int,
    all_rows: list[dict[str, str]],
    best_rows: list[dict[str, str]],
    subtemplate_rows: list[dict[str, str]],
    accept_rule: str,
    accept_min_inliers: int,
    accept_max_hamming: float,
    accept_mid_hamming: float,
    accept_low_hamming: float,
    accept_strict_inliers: int,
    accept_min_weighted_inliers: float,
    freq_close_distance: int,
    freq_filter: bool,
    freq_max_close_frames: int,
) -> None:
    accepted = [row for row in best_rows if row["accepted"] == "yes"]
    multi_accepted = [row for row in subtemplate_rows if row["multi_accepted"] == "yes"]
    with path.open("w", encoding="utf-8") as fp:
        fp.write("FT9201 corpus match report\n")
        fp.write("==========================\n\n")
        fp.write(f"probes: {probe_count}\n")
        fp.write(f"gallery_frames: {gallery_count}\n")
        fp.write(f"comparisons: {len(all_rows)}\n")
        fp.write(f"accept_rule: {accept_rule}\n")
        fp.write(f"accept_min_inliers: {accept_min_inliers}\n")
        fp.write(f"accept_max_hamming: {accept_max_hamming:.2f}\n")
        fp.write(f"accept_mid_hamming: {accept_mid_hamming:.2f}\n")
        fp.write(f"accept_low_hamming: {accept_low_hamming:.2f}\n")
        fp.write(f"accept_strict_inliers: {accept_strict_inliers}\n")
        fp.write(f"accept_min_weighted_inliers: {accept_min_weighted_inliers:.3f}\n")
        fp.write(f"freq_close_distance: {freq_close_distance}\n")
        fp.write(f"freq_filter: {'yes' if freq_filter else 'no'}\n")
        fp.write(f"freq_max_close_frames: {freq_max_close_frames}\n")
        fp.write(f"accepted_best_matches: {len(accepted)}\n\n")
        fp.write(f"multi_accepted_matches: {len(multi_accepted)}\n\n")

        fp.write("best_matches:\n")
        for row in best_rows:
            fp.write(
                f"- {row['probe']} -> {row['gallery']}: "
                f"accepted={row['accepted']} inliers={row['ransac_inliers']} "
                f"avg_inlier_hamming={row['avg_inlier_hamming']} "
                f"weighted_inliers={row['weighted_inliers']} "
                f"geometry_score={row['geometry_score']} "
                f"residual_rms={row['residual_rms']} "
                f"overlap={row['overlap_ratio']} "
                f"neighbor={row['neighbor_consistency']} "
                f"angle_deg={row['angle_deg']} tx={row['tx']} ty={row['ty']}\n"
            )

        fp.write("\nmulti_subtemplate_scores:\n")
        for row in subtemplate_rows:
            fp.write(
                f"- {row['probe']}: multi_accepted={row['multi_accepted']} "
                f"accepted_subtemplates={row['accepted_subtemplates']} "
                f"evidence_subtemplates={row['evidence_subtemplates']} "
                f"weighted_evidence={row['weighted_evidence']} "
                f"aggregate_score={row['aggregate_score']} top_galleries={row['top_galleries']}\n"
            )


def run_match_dir(args: argparse.Namespace) -> int:
    probe_inputs = discover_corpus_inputs([args.probe_dir])
    if not probe_inputs:
        print(f"no .raw or .pgm probe images found in {args.probe_dir}")
        return 1

    allowed_names = load_template_names(args.template_csv) if args.template_csv else None
    galleries = load_gallery_frames(args.corpus_dir, allowed_names)
    if not galleries:
        print(f"no corpus frame feature CSVs found under {args.corpus_dir}")
        return 1
    frequencies = compute_descriptor_frequencies(galleries, args.freq_close_distance)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    probes: list[CorpusFrame] = []
    for input_path in probe_inputs:
        probe = write_feature_outputs(
            input_path,
            args.output_dir / "probes",
            args.width,
            args.height,
            args.max_features,
            args.min_response_pct,
            args.min_coherence,
            args.border,
            args.descriptor_mode,
        )
        probes.append(probe)
        print(f"{input_path}: features={len(probe.features)}", flush=True)

    all_rows: list[dict[str, str]] = []
    best_rows: list[dict[str, str]] = []
    subtemplate_rows: list[dict[str, str]] = []
    for probe in probes:
        probe_rows = []
        for gallery in galleries:
            gallery_frequencies = [
                frequencies[(gallery.name, idx)]
                for idx in range(len(gallery.features))
            ]
            row = match_row(
                probe.path.name,
                gallery.name,
                probe.features,
                gallery.features,
                gallery_frequencies,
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
                args.freq_filter,
                args.freq_max_close_frames,
                args.accept_min_weighted_inliers,
            )
            probe_rows.append(row)

        ranked_rows = sorted(probe_rows, key=match_row_sort_key, reverse=True)
        for rank, row in enumerate(ranked_rows, start=1):
            row["rank"] = str(rank)
            all_rows.append(row)
        best = ranked_rows[0]
        best_rows.append(best)

        top_rows = ranked_rows[:args.multi_top]
        evidence_rows = [
            row for row in top_rows
            if int(row["ransac_inliers"]) >= args.multi_min_inliers
            and row["avg_inlier_hamming"]
            and float(row["avg_inlier_hamming"]) <= args.multi_max_hamming
        ]
        accepted_rows = [row for row in top_rows if row["accepted"] == "yes"]
        aggregate_score = sum(float(row["score"]) for row in evidence_rows)
        weighted_evidence = sum(float(row["weighted_inliers"]) for row in evidence_rows)
        total_inliers = sum(int(row["ransac_inliers"]) for row in evidence_rows)
        score_accept = args.multi_min_score > 0.0 and aggregate_score >= args.multi_min_score
        multi_accepted = (
            len(accepted_rows) >= args.multi_min_accepted
            or score_accept
        )
        subtemplate_rows.append({
            "probe": probe.path.name,
            "multi_accepted": "yes" if multi_accepted else "no",
            "score_accepted": "yes" if score_accept else "no",
            "accepted_subtemplates": str(len(accepted_rows)),
            "evidence_subtemplates": str(len(evidence_rows)),
            "total_evidence_inliers": str(total_inliers),
            "weighted_evidence": f"{weighted_evidence:.3f}",
            "aggregate_score": f"{aggregate_score:.2f}",
            "best_gallery": best["gallery"],
            "best_accepted": best["accepted"],
            "best_inliers": best["ransac_inliers"],
            "best_avg_inlier_hamming": best["avg_inlier_hamming"],
            "best_geometry_score": best["geometry_score"],
            "top_galleries": ";".join(
                f"{row['gallery']}:{row['ransac_inliers']}:{row['avg_inlier_hamming'] or '-'}:{row['geometry_score']}:{row['accepted']}"
                for row in top_rows
            ),
        })
        print(
            f"best {probe.path.name} -> {best['gallery']}: "
            f"accepted={best['accepted']} inliers={best['ransac_inliers']} "
            f"avg_inlier_hamming={best['avg_inlier_hamming']}",
            flush=True,
        )

    fieldnames = [
        "rank",
        "probe",
        "gallery",
        "probe_features",
        "gallery_features",
        "gallery_features_used",
        "matches",
        "avg_hamming",
        "ransac_inliers",
        "avg_inlier_hamming",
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
    all_csv = args.output_dir / "all-matches.csv"
    with all_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(all_rows, key=lambda r: (r["probe"], int(r["rank"]))))

    best_csv = args.output_dir / "best-matches.csv"
    with best_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(best_rows)

    subtemplate_csv = args.output_dir / "subtemplate-scores.csv"
    with subtemplate_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "probe",
            "multi_accepted",
            "score_accepted",
            "accepted_subtemplates",
            "evidence_subtemplates",
            "total_evidence_inliers",
            "weighted_evidence",
            "aggregate_score",
            "best_gallery",
            "best_accepted",
            "best_inliers",
            "best_avg_inlier_hamming",
            "best_geometry_score",
            "top_galleries",
        ])
        writer.writeheader()
        writer.writerows(subtemplate_rows)

    write_match_dir_report(
        args.output_dir / "match-report.txt",
        len(probes),
        len(galleries),
        all_rows,
        best_rows,
        subtemplate_rows,
        args.accept_rule,
        args.accept_min_inliers,
        args.accept_max_hamming,
        args.accept_mid_hamming,
        args.accept_low_hamming,
        args.accept_strict_inliers,
        args.accept_min_weighted_inliers,
        args.freq_close_distance,
        args.freq_filter,
        args.freq_max_close_frames,
    )

    print(f"match-dir complete: {args.output_dir}")
    print(f"wrote {all_csv}")
    print(f"wrote {best_csv}")
    print(f"wrote {subtemplate_csv}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument("inputs", nargs="+", type=Path)
    extract.add_argument("--output-dir", type=Path, default=Path("captures/features"))
    extract.add_argument("--width", type=int, default=WIDTH)
    extract.add_argument("--height", type=int, default=HEIGHT)
    extract.add_argument("--max-features", type=int, default=32)
    extract.add_argument("--min-response-pct", type=float, default=75.0)
    extract.add_argument("--min-coherence", type=float, default=0.18)
    extract.add_argument("--border", type=int, default=10)
    extract.add_argument("--descriptor-mode", choices=["random", "context", "hybrid", "profile"], default="random")

    match = sub.add_parser("match")
    match.add_argument("probe_csv", type=Path)
    match.add_argument("gallery_csv", type=Path)
    match.add_argument("--max-distance", type=int, default=84)
    match.add_argument("--ratio", type=float, default=0.9)
    match.add_argument("--mutual", action="store_true")
    match.add_argument("--ransac-error", type=float, default=8.0)

    corpus = sub.add_parser("corpus")
    corpus.add_argument("inputs", nargs="+", type=Path)
    corpus.add_argument("--output-dir", type=Path, default=Path("captures/feature-corpus"))
    corpus.add_argument("--width", type=int, default=WIDTH)
    corpus.add_argument("--height", type=int, default=HEIGHT)
    corpus.add_argument("--max-features", type=int, default=32)
    corpus.add_argument("--min-response-pct", type=float, default=75.0)
    corpus.add_argument("--min-coherence", type=float, default=0.18)
    corpus.add_argument("--border", type=int, default=10)
    corpus.add_argument("--descriptor-mode", choices=["random", "context", "hybrid", "profile"], default="random")
    corpus.add_argument("--max-distance", type=int, default=84)
    corpus.add_argument("--ratio", type=float, default=0.85)
    corpus.add_argument("--mutual", action=argparse.BooleanOptionalAction, default=True)
    corpus.add_argument("--ransac-error", type=float, default=8.0)
    corpus.add_argument("--min-inliers", type=int, default=3)
    corpus.add_argument("--min-support", type=int, default=2)
    corpus.add_argument("--cluster-min-inliers", type=int, default=3)
    corpus.add_argument("--cluster-max-hamming", type=float, default=32.0)
    corpus.add_argument("--edge-max-hamming", type=int, default=48)
    corpus.add_argument("--conflict-free-clusters", action=argparse.BooleanOptionalAction, default=True)

    match_dir = sub.add_parser("match-dir")
    match_dir.add_argument("probe_dir", type=Path)
    match_dir.add_argument("corpus_dir", type=Path)
    match_dir.add_argument("--template-csv", type=Path)
    match_dir.add_argument("--output-dir", type=Path, default=Path("captures/corpus-match"))
    match_dir.add_argument("--width", type=int, default=WIDTH)
    match_dir.add_argument("--height", type=int, default=HEIGHT)
    match_dir.add_argument("--max-features", type=int, default=32)
    match_dir.add_argument("--min-response-pct", type=float, default=75.0)
    match_dir.add_argument("--min-coherence", type=float, default=0.18)
    match_dir.add_argument("--border", type=int, default=10)
    match_dir.add_argument("--descriptor-mode", choices=["random", "context", "hybrid", "profile"], default="random")
    match_dir.add_argument("--max-distance", type=int, default=84)
    match_dir.add_argument("--ratio", type=float, default=0.85)
    match_dir.add_argument("--mutual", action=argparse.BooleanOptionalAction, default=True)
    match_dir.add_argument("--ransac-error", type=float, default=8.0)
    match_dir.add_argument("--accept-rule", choices=["composite", "simple", "strict"], default="composite")
    match_dir.add_argument("--accept-min-inliers", type=int, default=3)
    match_dir.add_argument("--accept-max-hamming", type=float, default=32.0)
    match_dir.add_argument("--accept-mid-hamming", type=float, default=16.0)
    match_dir.add_argument("--accept-low-hamming", type=float, default=12.0)
    match_dir.add_argument("--accept-strict-inliers", type=int, default=5)
    match_dir.add_argument("--accept-min-weighted-inliers", type=float, default=0.0)
    match_dir.add_argument("--multi-top", type=int, default=5)
    match_dir.add_argument("--multi-min-inliers", type=int, default=2)
    match_dir.add_argument("--multi-max-hamming", type=float, default=32.0)
    match_dir.add_argument("--multi-min-accepted", type=int, default=1)
    match_dir.add_argument("--multi-min-score", type=float, default=0.0)
    match_dir.add_argument("--freq-close-distance", type=int, default=32)
    match_dir.add_argument("--freq-max-close-frames", type=int, default=12)
    match_dir.add_argument("--freq-filter", action=argparse.BooleanOptionalAction, default=False)

    audit = sub.add_parser("descriptor-audit")
    audit.add_argument("corpus_dir", type=Path)
    audit.add_argument("--output-dir", type=Path, default=Path("captures/descriptor-audit"))
    audit.add_argument("--close-distance", type=int, default=32)
    audit.add_argument("--min-balance", type=float, default=0.35)
    audit.add_argument("--min-patch-std", type=float, default=8.0)
    audit.add_argument("--max-close-frames", type=int, default=4)

    template = sub.add_parser("template-build")
    template.add_argument("corpus_dir", type=Path)
    template.add_argument("--output-dir", type=Path, default=Path("captures/template"))
    template.add_argument("--selection-mode", choices=["support", "diverse"], default="support")
    template.add_argument("--max-subtemplates", type=int, default=12)
    template.add_argument("--min-score", type=float, default=1.0)
    template.add_argument("--min-pair-inliers", type=int, default=3)
    template.add_argument("--max-pair-hamming", type=float, default=24.0)
    template.add_argument("--duplicate-inliers", type=int, default=5)
    template.add_argument("--duplicate-hamming", type=float, default=16.0)
    template.add_argument("--spatial-x-bins", type=int, default=4)
    template.add_argument("--spatial-y-bins", type=int, default=5)
    template.add_argument("--orientation-bins", type=int, default=12)
    template.add_argument("--combined-orientation-bins", type=int, default=6)
    template.add_argument("--support-weight", type=float, default=2.0)
    template.add_argument("--spatial-weight", type=float, default=1.0)
    template.add_argument("--orientation-weight", type=float, default=1.0)
    template.add_argument("--combined-weight", type=float, default=0.25)

    args = parser.parse_args()

    if args.command == "extract":
        for input_path in args.inputs:
            frame = write_feature_outputs(
                input_path,
                args.output_dir,
                args.width,
                args.height,
                args.max_features,
                args.min_response_pct,
                args.min_coherence,
                args.border,
                args.descriptor_mode,
            )
            print(f"{input_path}: features={len(frame.features)} output={frame.output_dir}")
        return 0

    if args.command == "match":
        probe = load_feature_csv(args.probe_csv)
        gallery = load_feature_csv(args.gallery_csv)
        matches = match_features(probe, gallery, args.max_distance, args.ratio, args.mutual)
        avg_dist = sum(m[2] for m in matches) / len(matches) if matches else 0.0
        angle, tx, ty, inliers = ransac_similarity(probe, gallery, matches, args.ransac_error)
        avg_inlier_dist = sum(m[2] for m in inliers) / len(inliers) if inliers else 0.0
        print(
            f"probe_features={len(probe)} gallery_features={len(gallery)} "
            f"matches={len(matches)} avg_hamming={avg_dist:.1f} "
            f"ransac_inliers={len(inliers)} avg_inlier_hamming={avg_inlier_dist:.1f} "
            f"angle_deg={math.degrees(angle):.1f} tx={tx:.1f} ty={ty:.1f}"
        )
        inlier_set = {(i, j) for i, j, _ in inliers}
        for i, j, d in matches:
            label = "inlier" if (i, j) in inlier_set else "outlier"
            print(f"{i},{j},{d},{label},{probe[i].x},{probe[i].y},{gallery[j].x},{gallery[j].y}")
        return 0

    if args.command == "corpus":
        return run_corpus(args)

    if args.command == "match-dir":
        return run_match_dir(args)

    if args.command == "descriptor-audit":
        return run_descriptor_audit(args)

    if args.command == "template-build":
        return run_template_build(args)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
