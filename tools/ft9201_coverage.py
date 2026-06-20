#!/usr/bin/env python3
"""Build a diagnostic FT9201 coverage mosaic from captured raw frames."""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


WIDTH = 64
HEIGHT = 80
FRAME_PIXELS = WIDTH * HEIGHT


@dataclass
class FrameStats:
    minimum: int
    maximum: int
    p05: int
    p95: int
    spread95: int
    mean: float


@dataclass
class Placement:
    order: int
    frame: int
    parent: int | None
    score: float
    x: int
    y: int
    rotation: float
    dx: int
    dy: int
    overlap: int
    unique_pixels: int
    coverage_score: float


def read_pgm(path: Path) -> bytes:
    data = path.read_bytes()
    pos = 0

    def token() -> str:
        nonlocal pos
        while pos < len(data):
            if data[pos] == ord("#"):
                while pos < len(data) and data[pos] not in (10, 13):
                    pos += 1
            elif chr(data[pos]).isspace():
                pos += 1
            else:
                break
        start = pos
        while pos < len(data) and not chr(data[pos]).isspace():
            pos += 1
        return data[start:pos].decode("ascii")

    magic = token()
    width = int(token())
    height = int(token())
    maxval = int(token())
    if width != WIDTH or height != HEIGHT:
        raise ValueError(f"{path} is {width}x{height}, expected {WIDTH}x{HEIGHT}")
    if maxval <= 0 or maxval > 255:
        raise ValueError(f"{path} has unsupported maxval {maxval}")

    if magic == "P5":
        while pos < len(data) and chr(data[pos]).isspace():
            pos += 1
        body = data[pos:pos + FRAME_PIXELS]
        if len(body) != FRAME_PIXELS:
            raise ValueError(f"{path} has short PGM data")
        if maxval == 255:
            return body
        return bytes(max(0, min(255, v * 255 // maxval)) for v in body)

    if magic == "P2":
        vals = []
        for _ in range(FRAME_PIXELS):
            vals.append(max(0, min(255, int(token()) * 255 // maxval)))
        return bytes(vals)

    raise ValueError(f"{path} has unsupported PGM magic {magic}")


def read_frame(path: Path) -> bytes:
    if path.suffix.lower() == ".pgm":
        return read_pgm(path)

    data = path.read_bytes()
    if len(data) != FRAME_PIXELS:
        raise ValueError(f"{path} is {len(data)} bytes, expected {FRAME_PIXELS}")
    return data


def write_pgm(path: Path, pixels: bytes | list[int], width: int, height: int) -> None:
    if isinstance(pixels, bytes):
        payload = pixels
    else:
        payload = bytes(max(0, min(255, int(v))) for v in pixels)
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + payload)
    fix_output_owner(path)


def fix_output_owner(path: Path) -> None:
    uid = os.environ.get("SUDO_UID")
    gid = os.environ.get("SUDO_GID")
    if uid is None or gid is None:
        return
    try:
        os.chown(path, int(uid), int(gid))
    except (OSError, ValueError):
        pass


def percentile(sorted_vals: list[int], pct: float) -> int:
    idx = int((len(sorted_vals) - 1) * pct)
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def frame_stats(frame: bytes) -> FrameStats:
    vals = list(frame)
    ordered = sorted(vals)
    p05 = percentile(ordered, 0.05)
    p95 = percentile(ordered, 0.95)
    return FrameStats(
        minimum=ordered[0],
        maximum=ordered[-1],
        p05=p05,
        p95=p95,
        spread95=p95 - p05,
        mean=sum(vals) / len(vals),
    )


def normalize(pixels: bytes) -> list[int]:
    vals = list(pixels)
    ordered = sorted(vals)
    lo = percentile(ordered, 0.01)
    hi = percentile(ordered, 0.99)
    if hi <= lo:
        return vals
    return [max(0, min(255, (v - lo) * 255 // (hi - lo))) for v in vals]


def edge_image(img: list[int], width: int, height: int) -> list[int]:
    out = [0] * (width * height)
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            i = row + x
            gx = abs(img[i + 1] - img[i - 1])
            gy = abs(img[i + width] - img[i - width])
            out[i] = min(255, gx + gy)
    return out


def rotate(img: list[int], width: int, height: int, angle_deg: float) -> list[int | None]:
    if angle_deg == 0:
        return list(img)

    angle = math.radians(angle_deg)
    ca = math.cos(angle)
    sa = math.sin(angle)
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    out: list[int | None] = [None] * (width * height)

    for y in range(height):
        yy = y - cy
        for x in range(width):
            xx = x - cx
            sx = ca * xx + sa * yy + cx
            sy = -sa * xx + ca * yy + cy
            ix = int(round(sx))
            iy = int(round(sy))
            if 0 <= ix < width and 0 <= iy < height:
                out[y * width + x] = img[iy * width + ix]
    return out


def downsample(img: list[int | None], width: int, height: int, factor: int) -> tuple[list[int | None], int, int]:
    out_w = width // factor
    out_h = height // factor
    out: list[int | None] = []
    for oy in range(out_h):
        for ox in range(out_w):
            vals = []
            for y in range(oy * factor, (oy + 1) * factor):
                for x in range(ox * factor, (ox + 1) * factor):
                    v = img[y * width + x]
                    if v is not None:
                        vals.append(v)
            out.append(sum(vals) // len(vals) if vals else None)
    return out, out_w, out_h


def ncc_at(a: list[int | None], b: list[int | None], width: int, height: int, dx: int, dy: int) -> tuple[float, int]:
    pairs = []
    for y in range(height):
        by = y - dy
        if by < 0 or by >= height:
            continue
        for x in range(width):
            bx = x - dx
            if bx < 0 or bx >= width:
                continue
            av = a[y * width + x]
            bv = b[by * width + bx]
            if av is not None and bv is not None:
                pairs.append((av, bv))

    n = len(pairs)
    if n < 40:
        return -1.0, n

    ma = sum(p[0] for p in pairs) / n
    mb = sum(p[1] for p in pairs) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for av, bv in pairs:
        aa = av - ma
        bb = bv - mb
        num += aa * bb
        da += aa * aa
        db += bb * bb

    if da <= 0 or db <= 0:
        return -1.0, n
    return num / math.sqrt(da * db), n


def best_match(ref_edge: list[int], mov_edge: list[int], factor: int = 4) -> tuple[float, int, int, float, int]:
    ref_ds, ds_w, ds_h = downsample(ref_edge, WIDTH, HEIGHT, factor)
    best = (-1.0, 0, 0, 0.0, 0)

    for angle in (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0):
        rot = rotate(mov_edge, WIDTH, HEIGHT, angle)
        mov_ds, _, _ = downsample(rot, WIDTH, HEIGHT, factor)
        for dy in range(-ds_h + 8, ds_h - 7):
            for dx in range(-ds_w + 8, ds_w - 7):
                score, overlap = ncc_at(ref_ds, mov_ds, ds_w, ds_h, dx, dy)
                if score > best[0]:
                    best = (score, dx * factor, dy * factor, angle, overlap * factor * factor)

    return best


def contact_sheet(frames: list[list[int]], cols: int = 5) -> tuple[list[int], int, int]:
    pad = 4
    rows = (len(frames) + cols - 1) // cols
    out_w = cols * WIDTH + (cols + 1) * pad
    out_h = rows * HEIGHT + (rows + 1) * pad
    out = [255] * (out_w * out_h)
    for idx, frame in enumerate(frames):
        cx = idx % cols
        cy = idx // cols
        x0 = pad + cx * (WIDTH + pad)
        y0 = pad + cy * (HEIGHT + pad)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                out[(y0 + y) * out_w + x0 + x] = frame[y * WIDTH + x]
    return out, out_w, out_h


def compose_mosaic(frames: list[list[int]], placements: list[Placement]) -> tuple[list[int], int, int, int]:
    corners = []
    rotated: dict[int, list[int | None]] = {}
    for p in placements:
        img = rotate(frames[p.frame - 1], WIDTH, HEIGHT, p.rotation)
        rotated[p.frame] = img
        corners.append((p.x, p.y))
        corners.append((p.x + WIDTH, p.y + HEIGHT))

    min_x = min(x for x, _ in corners)
    min_y = min(y for _, y in corners)
    max_x = max(x for x, _ in corners)
    max_y = max(y for _, y in corners)
    out_w = max_x - min_x
    out_h = max_y - min_y
    sums = [0] * (out_w * out_h)
    counts = [0] * (out_w * out_h)

    for p in placements:
        img = rotated[p.frame]
        for y in range(HEIGHT):
            for x in range(WIDTH):
                v = img[y * WIDTH + x]
                if v is None:
                    continue
                ox = p.x + x - min_x
                oy = p.y + y - min_y
                j = oy * out_w + ox
                sums[j] += v
                counts[j] += 1

    occupied = sum(1 for c in counts if c)
    out = [255 if counts[i] == 0 else sums[i] // counts[i] for i in range(out_w * out_h)]
    return out, out_w, out_h, occupied


def unique_area(placements: list[Placement], candidate: tuple[int, int, float] | None = None) -> int:
    occupied: set[tuple[int, int]] = set()
    items = [(p.x, p.y, p.rotation) for p in placements]
    if candidate is not None:
        items.append(candidate)
    for x0, y0, angle in items:
        mask = rotate([1] * FRAME_PIXELS, WIDTH, HEIGHT, angle)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                if mask[y * WIDTH + x] is not None:
                    occupied.add((x0 + x, y0 + y))
    return len(occupied)


def analyze(frame_paths: list[Path], out_dir: Path, target_pixels: int, min_spread: int) -> None:
    frames_raw = [read_frame(p) for p in frame_paths]
    stats = [frame_stats(f) for f in frames_raw]
    usable_indexes = [i for i, s in enumerate(stats) if s.spread95 >= min_spread]
    if not usable_indexes:
        raise SystemExit("no usable frames after quality filtering")

    norm = [normalize(frames_raw[i]) for i in usable_indexes]
    edges = [edge_image(f, WIDTH, HEIGHT) for f in norm]

    sheet, sheet_w, sheet_h = contact_sheet(norm)
    write_pgm(out_dir / "coverage-contact-sheet.pgm", sheet, sheet_w, sheet_h)

    placements: list[Placement] = [
        Placement(
            order=1,
            frame=usable_indexes[0] + 1,
            parent=None,
            score=1.0,
            x=0,
            y=0,
            rotation=0.0,
            dx=0,
            dy=0,
            overlap=FRAME_PIXELS,
            unique_pixels=FRAME_PIXELS,
            coverage_score=min(100.0, FRAME_PIXELS * 100.0 / target_pixels),
        )
    ]
    placed_local = {0}

    matches = {}
    for parent in range(len(norm)):
        for child in range(len(norm)):
            if parent != child:
                matches[(parent, child)] = best_match(edges[parent], edges[child])

    while len(placed_local) < len(norm):
        best = None
        for parent_local in placed_local:
            parent_place = next(p for p in placements if p.frame == usable_indexes[parent_local] + 1)
            for child_local in range(len(norm)):
                if child_local in placed_local:
                    continue
                score, dx, dy, angle, overlap = matches[(parent_local, child_local)]
                candidate = (score, parent_local, child_local, parent_place.x + dx, parent_place.y + dy, angle, dx, dy, overlap)
                if best is None or candidate[0] > best[0]:
                    best = candidate
        if best is None:
            break

        score, parent_local, child_local, x, y, angle, dx, dy, overlap = best
        new_unique = unique_area(placements, (x, y, angle))
        placements.append(
            Placement(
                order=len(placements) + 1,
                frame=usable_indexes[child_local] + 1,
                parent=usable_indexes[parent_local] + 1,
                score=score,
                x=x,
                y=y,
                rotation=angle,
                dx=dx,
                dy=dy,
                overlap=overlap,
                unique_pixels=new_unique,
                coverage_score=min(100.0, new_unique * 100.0 / target_pixels),
            )
        )
        placed_local.add(child_local)

    mosaic, mosaic_w, mosaic_h, occupied = compose_mosaic(norm, placements)
    write_pgm(out_dir / "coverage-mosaic.pgm", mosaic, mosaic_w, mosaic_h)

    with (out_dir / "coverage-placements.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "frame",
            "raw",
            "usable",
            "placement_order",
            "parent",
            "score",
            "x",
            "y",
            "rotation_deg",
            "dx_from_parent",
            "dy_from_parent",
            "overlap_pixels",
            "unique_pixels",
            "coverage_score",
            "min",
            "max",
            "p05",
            "p95",
            "spread95",
            "mean",
        ])
        placed_by_frame = {p.frame: p for p in placements}
        for idx, path in enumerate(frame_paths, 1):
            s = stats[idx - 1]
            p = placed_by_frame.get(idx)
            writer.writerow([
                idx,
                path.name,
                "yes" if p else "no",
                "" if not p else p.order,
                "" if not p or p.parent is None else p.parent,
                "" if not p else f"{p.score:.4f}",
                "" if not p else p.x,
                "" if not p else p.y,
                "" if not p else f"{p.rotation:.1f}",
                "" if not p else p.dx,
                "" if not p else p.dy,
                "" if not p else p.overlap,
                "" if not p else p.unique_pixels,
                "" if not p else f"{p.coverage_score:.1f}",
                s.minimum,
                s.maximum,
                s.p05,
                s.p95,
                s.spread95,
                f"{s.mean:.2f}",
            ])
    fix_output_owner(out_dir / "coverage-placements.csv")

    report = [
        "FT9201 coverage report",
        "",
        f"input_frames: {len(frame_paths)}",
        f"usable_frames: {len(placements)}",
        f"min_spread95: {min_spread}",
        f"target_pixels: {target_pixels}",
        f"mosaic_size: {mosaic_w}x{mosaic_h}",
        f"occupied_pixels: {occupied}",
        f"final_coverage_score: {placements[-1].coverage_score:.1f}",
        "",
        "This mosaic is diagnostic. It uses edge-image normalized correlation over",
        "small partial fingerprint patches and should not be treated as a secure",
        "matcher or proof of exact physical placement.",
    ]
    (out_dir / "coverage-report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    fix_output_owner(out_dir / "coverage-report.txt")


def latest_capture_dir(base: Path) -> Path:
    dirs = [p for p in base.iterdir() if p.is_dir()]
    if not dirs:
        raise SystemExit(f"no capture directories found under {base}")
    return max(dirs, key=lambda p: p.stat().st_mtime)


def run_capture(args: argparse.Namespace) -> Path:
    cmd = [
        str(args.probe),
        "capture-many",
        "--count",
        str(args.count),
        "--output-dir",
        str(args.output_dir),
    ]
    subprocess.run(cmd, check=True)
    return latest_capture_dir(args.output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--target-pixels", type=int, default=20000)
    common.add_argument("--min-spread95", type=int, default=40)

    analyze_parser = sub.add_parser("analyze", parents=[common])
    analyze_parser.add_argument("capture_dir", type=Path)

    capture_parser = sub.add_parser("capture", parents=[common])
    capture_parser.add_argument("--count", type=int, default=20)
    capture_parser.add_argument("--output-dir", type=Path, default=Path("captures"))
    capture_parser.add_argument("--probe", type=Path, default=Path("./tools/ft9201_probe"))

    args = parser.parse_args()

    if args.command == "capture":
        capture_dir = run_capture(args)
    else:
        capture_dir = args.capture_dir

    frame_paths = sorted(capture_dir.glob("sample-*.raw"))
    if not frame_paths:
        frame_paths = sorted(capture_dir.glob("frame-*.raw"))
    if not frame_paths:
        frame_paths = sorted(capture_dir.glob("*.raw"))
    if not frame_paths:
        frame_paths = sorted(capture_dir.glob("sample-*.pgm"))
    if not frame_paths:
        frame_paths = sorted(capture_dir.glob("frame-*.pgm"))
    if not frame_paths:
        frame_paths = sorted(capture_dir.glob("*.pgm"))
    if not frame_paths:
        raise SystemExit(f"no raw or PGM frames found in {capture_dir}")

    analyze(frame_paths, capture_dir, args.target_pixels, args.min_spread95)
    print(f"analyzed {len(frame_paths)} frame(s) in {capture_dir}")
    print(f"wrote {capture_dir / 'coverage-contact-sheet.pgm'}")
    print(f"wrote {capture_dir / 'coverage-mosaic.pgm'}")
    print(f"wrote {capture_dir / 'coverage-placements.csv'}")
    print(f"wrote {capture_dir / 'coverage-report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
