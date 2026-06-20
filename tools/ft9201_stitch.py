#!/usr/bin/env python3
"""Extract and best-effort stitch FT9201 enrollment frames from USBPcap pcapng."""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path


WIDTH = 64
HEIGHT = 80
FRAME_PIXELS = WIDTH * HEIGHT
USBPCAP_HEADER_LEN = 27


def iter_pcapng_packets(path: Path):
    data = path.read_bytes()
    off = 0
    while off + 12 <= len(data):
        block_type, block_len = struct.unpack_from("<II", data, off)
        if block_len < 12 or off + block_len > len(data):
            raise ValueError(f"invalid pcapng block at 0x{off:x}")
        if block_type == 0x00000006:
            caplen = struct.unpack_from("<I", data, off + 20)[0]
            packet_off = off + 28
            yield data[packet_off : packet_off + caplen]
        off += block_len


def usbpcap_payload(packet: bytes) -> tuple[int, bytes] | None:
    if len(packet) < USBPCAP_HEADER_LEN:
        return None
    header_len = struct.unpack_from("<H", packet, 0)[0]
    if header_len < USBPCAP_HEADER_LEN or header_len > len(packet):
        return None
    endpoint = packet[21]
    return endpoint, packet[header_len:]


def extract_frames(pcapng: Path) -> list[bytes]:
    frames: list[bytes] = []
    pending: bytes | None = None

    for packet in iter_pcapng_packets(pcapng):
        parsed = usbpcap_payload(packet)
        if parsed is None:
            continue
        endpoint, payload = parsed
        if endpoint != 0x83:
            continue

        if len(payload) == 5120 and payload.startswith(b"\xc5\xc5"):
            pending = payload
            continue

        if pending is not None and len(payload) == 2:
            logical = pending + payload
            if len(logical) != FRAME_PIXELS + 2:
                raise ValueError(f"unexpected logical frame size {len(logical)}")
            frames.append(logical[2:])
            pending = None

    return frames


def write_pgm(path: Path, pixels: bytes | list[int], width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(pixels, list):
        payload = bytes(max(0, min(255, int(v))) for v in pixels)
    else:
        payload = pixels
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + payload)


def normalize(pixels: bytes) -> list[int]:
    vals = list(pixels)
    ordered = sorted(vals)
    lo = ordered[max(0, len(ordered) // 100)]
    hi = ordered[min(len(ordered) - 1, len(ordered) * 99 // 100)]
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


def best_match(ref_edge: list[int], mov_edge: list[int], factor: int = 4):
    ref_ds, ds_w, ds_h = downsample(ref_edge, WIDTH, HEIGHT, factor)
    best = (-1.0, 0, 0, 0.0, 0)

    for angle in (-10.0, 0.0, 10.0):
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


def compose_mosaic(frames: list[list[int]], placements: list[tuple[int, int, float] | None]):
    placed = [(i, p) for i, p in enumerate(placements) if p is not None]
    if not placed:
        return [], 0, 0

    corners = []
    rotated: dict[int, list[int | None]] = {}
    for i, (x0, y0, angle) in placed:
        img = rotate(frames[i], WIDTH, HEIGHT, angle)
        rotated[i] = img
        corners.append((x0, y0))
        corners.append((x0 + WIDTH, y0 + HEIGHT))

    min_x = min(x for x, _ in corners)
    min_y = min(y for _, y in corners)
    max_x = max(x for x, _ in corners)
    max_y = max(y for _, y in corners)
    out_w = max_x - min_x
    out_h = max_y - min_y
    sums = [0] * (out_w * out_h)
    counts = [0] * (out_w * out_h)

    for i, (x0, y0, _angle) in placed:
        img = rotated[i]
        for y in range(HEIGHT):
            for x in range(WIDTH):
                v = img[y * WIDTH + x]
                if v is None:
                    continue
                ox = x0 + x - min_x
                oy = y0 + y - min_y
                j = oy * out_w + ox
                sums[j] += v
                counts[j] += 1

    out = [255 if counts[i] == 0 else sums[i] // counts[i] for i in range(out_w * out_h)]
    return out, out_w, out_h


def stitch(frames: list[bytes], out_dir: Path) -> None:
    norm = [normalize(f) for f in frames]
    edges = [edge_image(f, WIDTH, HEIGHT) for f in norm]

    sheet, sheet_w, sheet_h = contact_sheet(norm)
    write_pgm(out_dir / "contact-sheet.pgm", sheet, sheet_w, sheet_h)

    placements: list[tuple[int, int, float] | None] = [None] * len(frames)
    placements[0] = (0, 0, 0.0)
    report = [
        "FT9201 enrollment stitch report",
        "",
        "Frames are 64x80 normalized patches extracted from the Windows enrollment pcap.",
        "Scores are normalized cross-correlation over downsampled edge images.",
        "Treat low-score placements as diagnostic, not a reliable reconstructed fingerprint.",
        "This pass precomputes directed pair matches and greedily adds the",
        "strongest unplaced frame connected to the placed set.",
        "",
        "frame parent score dx dy angle overlap",
        "001   root   1.000 0 0 0 5120",
    ]

    matches = {}
    for parent in range(len(frames)):
        for child in range(len(frames)):
            if parent == child:
                continue
            matches[(parent, child)] = best_match(edges[parent], edges[child])

    for _ in range(1, len(frames)):
        best = None
        for parent, parent_place in enumerate(placements):
            if parent_place is None:
                continue
            for child, child_place in enumerate(placements):
                if child_place is not None:
                    continue
                score, dx, dy, angle, overlap = matches[(parent, child)]
                candidate = (score, parent, child, dx, dy, angle, overlap)
                if best is None or candidate[0] > best[0]:
                    best = candidate
        if best is None:
            break

        score, parent, child, dx, dy, angle, overlap = best
        px, py, _ = placements[parent] or (0, 0, 0.0)
        placements[child] = (px + dx, py + dy, angle)
        report.append(
            f"{child + 1:03d}   {parent + 1:03d}    {score:.3f} {dx:+d} {dy:+d} {angle:+.0f} {overlap}"
        )

    mosaic, mosaic_w, mosaic_h = compose_mosaic(norm, placements)
    write_pgm(out_dir / "mosaic.pgm", mosaic, mosaic_w, mosaic_h)
    (out_dir / "stitch-report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcapng", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("captures/pcap-enrollment-stitch"))
    args = parser.parse_args()

    frames = extract_frames(args.pcapng)
    if not frames:
        raise SystemExit("no FT9201 image frames found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames, 1):
        raw_path = args.output_dir / f"frame-{idx:03d}.raw"
        pgm_path = args.output_dir / f"frame-{idx:03d}.pgm"
        raw_path.write_bytes(frame)
        write_pgm(pgm_path, frame, WIDTH, HEIGHT)

    stitch(frames, args.output_dir)
    print(f"extracted {len(frames)} frame(s) to {args.output_dir}")
    print(f"wrote {args.output_dir / 'contact-sheet.pgm'}")
    print(f"wrote {args.output_dir / 'mosaic.pgm'}")
    print(f"wrote {args.output_dir / 'stitch-report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
