#!/usr/bin/env python3
"""Generate FT9201 image preprocessing variants for NBIS experiments."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

WIDTH = 64
HEIGHT = 80


def clamp(v: float) -> int:
    if v < 0:
        return 0
    if v > 255:
        return 255
    return int(v + 0.5)


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * pct / 100.0))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def load_image(path: Path, width: int, height: int) -> tuple[int, int, list[int]]:
    data = path.read_bytes()
    if data.startswith(b"P5") or data.startswith(b"P2"):
        return load_pgm(data, path)
    expected = width * height
    if len(data) != expected:
        raise ValueError(f"{path}: raw size {len(data)} does not match {width}x{height}")
    return width, height, list(data)


def _pgm_token(data: bytes, pos: int) -> tuple[str, int]:
    n = len(data)
    while pos < n:
        c = data[pos]
        if c == ord("#"):
            while pos < n and data[pos] not in (10, 13):
                pos += 1
        elif chr(c).isspace():
            pos += 1
        else:
            break
    start = pos
    while pos < n and not chr(data[pos]).isspace():
        pos += 1
    return data[start:pos].decode("ascii"), pos


def load_pgm(data: bytes, path: Path) -> tuple[int, int, list[int]]:
    magic, pos = _pgm_token(data, 0)
    width_s, pos = _pgm_token(data, pos)
    height_s, pos = _pgm_token(data, pos)
    max_s, pos = _pgm_token(data, pos)
    width = int(width_s)
    height = int(height_s)
    maxval = int(max_s)
    if maxval <= 0 or maxval > 255:
        raise ValueError(f"{path}: unsupported PGM maxval {maxval}")
    if magic == "P2":
        pixels = []
        for _ in range(width * height):
            token, pos = _pgm_token(data, pos)
            pixels.append(clamp(int(token) * 255 / maxval))
        return width, height, pixels
    if magic == "P5":
        while pos < len(data) and chr(data[pos]).isspace():
            pos += 1
        body = data[pos:pos + width * height]
        if len(body) != width * height:
            raise ValueError(f"{path}: short PGM body")
        if maxval == 255:
            return width, height, list(body)
        return width, height, [clamp(v * 255 / maxval) for v in body]
    raise ValueError(f"{path}: unsupported PGM magic {magic}")


def write_pgm(path: Path, width: int, height: int, pixels: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
        fp.write(bytes(clamp(v) for v in pixels))


def invert(pixels: list[int]) -> list[int]:
    return [255 - v for v in pixels]


def stretch(pixels: list[int], lo_pct: float = 2.0, hi_pct: float = 98.0) -> list[int]:
    lo = percentile(pixels, lo_pct)
    hi = percentile(pixels, hi_pct)
    if hi <= lo:
        return pixels[:]
    return [clamp((v - lo) * 255 / (hi - lo)) for v in pixels]


def mean_filter(width: int, height: int, pixels: list[int], radius: int) -> list[float]:
    out: list[float] = []
    for y in range(height):
        for x in range(width):
            total = 0
            count = 0
            for yy in range(max(0, y - radius), min(height, y + radius + 1)):
                row = yy * width
                for xx in range(max(0, x - radius), min(width, x + radius + 1)):
                    total += pixels[row + xx]
                    count += 1
            out.append(total / count)
    return out


def local_stats(width: int, height: int, pixels: list[int], radius: int) -> tuple[list[float], list[float]]:
    means: list[float] = []
    stds: list[float] = []
    for y in range(height):
        for x in range(width):
            vals = []
            for yy in range(max(0, y - radius), min(height, y + radius + 1)):
                row = yy * width
                for xx in range(max(0, x - radius), min(width, x + radius + 1)):
                    vals.append(pixels[row + xx])
            mean = sum(vals) / len(vals)
            var = sum((v - mean) * (v - mean) for v in vals) / len(vals)
            means.append(mean)
            stds.append(math.sqrt(max(0.0, var)))
    return means, stds


def local_normalize(width: int, height: int, pixels: list[int], radius: int = 5) -> list[int]:
    mean = mean_filter(width, height, pixels, radius)
    centered = [pixels[i] - mean[i] + 128 for i in range(len(pixels))]
    return stretch([clamp(v) for v in centered], 1.0, 99.0)


def local_standardize(width: int, height: int, pixels: list[int],
                      radius: int = 7, target_std: float = 48.0) -> list[int]:
    means, stds = local_stats(width, height, pixels, radius)
    out = []
    for i, value in enumerate(pixels):
        std = max(stds[i], 8.0)
        out.append(clamp(128 + ((value - means[i]) * target_std / std)))
    return stretch(out, 1.0, 99.0)


def foreground_confidence(
    width: int,
    height: int,
    pixels: list[int],
    radius: int = 7,
    low_stddev: float = 5.0,
    high_stddev: float = 12.0,
    smooth_radius: int = 2,
) -> list[float]:
    span = max(high_stddev - low_stddev, float.fromhex("0x1.0p-52"))
    confidence: list[float] = []
    for y in range(height):
        for x in range(width):
            total = 0.0
            square_total = 0.0
            count = 0
            for yy in range(max(0, y - radius), min(height, y + radius + 1)):
                row = yy * width
                for xx in range(max(0, x - radius), min(width, x + radius + 1)):
                    value = float(pixels[row + xx])
                    total += value
                    square_total += value * value
                    count += 1
            mean = total / count
            variance = max(0.0, square_total / count - mean * mean)
            stddev = math.sqrt(variance)
            confidence.append(max(0.0, min(1.0, (stddev - low_stddev) / span)))

    smoothed: list[float] = []
    for y in range(height):
        for x in range(width):
            total = 0.0
            count = 0
            for yy in range(max(0, y - smooth_radius), min(height, y + smooth_radius + 1)):
                row = yy * width
                for xx in range(max(0, x - smooth_radius), min(width, x + smooth_radius + 1)):
                    total += confidence[row + xx]
                    count += 1
            smoothed.append(total / count)
    return smoothed


def apply_confidence(pixels: list[int], confidence: list[float]) -> list[int]:
    return [
        clamp(128.0 + (pixel - 128.0) * max(0.0, min(1.0, weight)))
        for pixel, weight in zip(pixels, confidence)
    ]


def unsharp(width: int, height: int, pixels: list[int], radius: int = 2, amount: float = 1.6) -> list[int]:
    blur = mean_filter(width, height, pixels, radius)
    return [clamp(pixels[i] + amount * (pixels[i] - blur[i])) for i in range(len(pixels))]


def highpass(width: int, height: int, pixels: list[int], radius: int = 5) -> list[int]:
    blur = mean_filter(width, height, pixels, radius)
    return stretch([clamp(128 + pixels[i] - blur[i]) for i in range(len(pixels))], 1.0, 99.0)


def gabor_kernel(theta: float, wavelength: float = 8.0, sigma: float = 3.2,
                 gamma: float = 0.55) -> tuple[int, list[float]]:
    radius = int(math.ceil(sigma * 2.5))
    size = radius * 2 + 1
    kernel: list[float] = []
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    mean = 0.0

    for y in range(-radius, radius + 1):
        for x in range(-radius, radius + 1):
            xp = x * cos_t + y * sin_t
            yp = -x * sin_t + y * cos_t
            envelope = math.exp(-(xp * xp + gamma * gamma * yp * yp) / (2 * sigma * sigma))
            value = envelope * math.cos(2 * math.pi * xp / wavelength)
            kernel.append(value)
            mean += value

    mean /= len(kernel)
    kernel = [v - mean for v in kernel]
    norm = sum(abs(v) for v in kernel)
    if norm > 0:
        kernel = [v / norm for v in kernel]
    return size, kernel


def convolve(width: int, height: int, pixels: list[int], size: int,
             kernel: list[float]) -> list[float]:
    radius = size // 2
    out: list[float] = []
    for y in range(height):
        for x in range(width):
            total = 0.0
            for ky in range(size):
                yy = min(height - 1, max(0, y + ky - radius))
                row = yy * width
                krow = ky * size
                for kx in range(size):
                    xx = min(width - 1, max(0, x + kx - radius))
                    total += pixels[row + xx] * kernel[krow + kx]
            out.append(total)
    return out


def sobel_gradients(width: int, height: int, pixels: list[int]) -> tuple[list[float], list[float]]:
    gx = [0.0] * (width * height)
    gy = [0.0] * (width * height)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            i = y * width + x
            tl = pixels[(y - 1) * width + x - 1]
            tc = pixels[(y - 1) * width + x]
            tr = pixels[(y - 1) * width + x + 1]
            ml = pixels[y * width + x - 1]
            mr = pixels[y * width + x + 1]
            bl = pixels[(y + 1) * width + x - 1]
            bc = pixels[(y + 1) * width + x]
            br = pixels[(y + 1) * width + x + 1]
            gx[i] = -tl - 2 * ml - bl + tr + 2 * mr + br
            gy[i] = -tl - 2 * tc - tr + bl + 2 * bc + br
    return gx, gy


def orientation_and_coherence(width: int, height: int, pixels: list[int],
                              radius: int = 5) -> tuple[list[float], list[float]]:
    gx, gy = sobel_gradients(width, height, pixels)
    orientations = [0.0] * (width * height)
    coherence = [0.0] * (width * height)

    for y in range(height):
        for x in range(width):
            gxx = 0.0
            gyy = 0.0
            gxy = 0.0
            for yy in range(max(0, y - radius), min(height, y + radius + 1)):
                row = yy * width
                for xx in range(max(0, x - radius), min(width, x + radius + 1)):
                    j = row + xx
                    gxx += gx[j] * gx[j]
                    gyy += gy[j] * gy[j]
                    gxy += gx[j] * gy[j]

            # Structure tensor gives gradient orientation. Ridge orientation is
            # perpendicular to it and is axial, so theta is modulo pi.
            grad_theta = 0.5 * math.atan2(2.0 * gxy, gxx - gyy)
            ridge_theta = (grad_theta + math.pi / 2.0) % math.pi
            denom = gxx + gyy
            coh = 0.0
            if denom > 0:
                coh = math.sqrt((gxx - gyy) * (gxx - gyy) + 4.0 * gxy * gxy) / denom
            orientations[y * width + x] = ridge_theta
            coherence[y * width + x] = max(0.0, min(1.0, coh))

    return orientations, coherence


def orientation_to_gray(orientations: list[float]) -> list[int]:
    return [clamp(theta * 255.0 / math.pi) for theta in orientations]


def coherence_to_gray(coherence: list[float]) -> list[int]:
    return [clamp(c * 255.0) for c in coherence]


def gabor_bank(width: int, height: int, pixels: list[int],
               orientations: int = 8) -> list[int]:
    # Normalize first so the filter responds to local ridge contrast rather than
    # global finger pressure. Use the strongest absolute orientation response.
    source = local_standardize(width, height, pixels)
    best = [0.0] * (width * height)

    for i in range(orientations):
        theta = math.pi * i / orientations
        size, kernel = gabor_kernel(theta)
        response = convolve(width, height, source, size, kernel)
        for j, value in enumerate(response):
            if abs(value) > abs(best[j]):
                best[j] = value

    # Keep polarity, but stretch robustly. Inversion variants are generated by
    # the caller, so this deliberately does not force ridges dark/light.
    return stretch([clamp(128 + v * 3.0) for v in best], 1.0, 99.0)


def scale_nearest(width: int, height: int, pixels: list[int], factor: int) -> tuple[int, int, list[int]]:
    out_w = width * factor
    out_h = height * factor
    out = []
    for y in range(out_h):
        src_y = y // factor
        for x in range(out_w):
            out.append(pixels[src_y * width + (x // factor)])
    return out_w, out_h, out


def scale_bilinear(width: int, height: int, pixels: list[int], factor: int) -> tuple[int, int, list[int]]:
    out_w = width * factor
    out_h = height * factor
    out: list[int] = []
    for y in range(out_h):
        gy = y / factor
        y0 = min(height - 1, int(math.floor(gy)))
        y1 = min(height - 1, y0 + 1)
        fy = gy - y0
        for x in range(out_w):
            gx = x / factor
            x0 = min(width - 1, int(math.floor(gx)))
            x1 = min(width - 1, x0 + 1)
            fx = gx - x0
            p00 = pixels[y0 * width + x0]
            p10 = pixels[y0 * width + x1]
            p01 = pixels[y1 * width + x0]
            p11 = pixels[y1 * width + x1]
            top = p00 * (1 - fx) + p10 * fx
            bot = p01 * (1 - fx) + p11 * fx
            out.append(clamp(top * (1 - fy) + bot * fy))
    return out_w, out_h, out


def add_border(width: int, height: int, pixels: list[int], border: int = 16) -> tuple[int, int, list[int]]:
    bg = int(sum(pixels) / len(pixels)) if pixels else 128
    out_w = width + border * 2
    out_h = height + border * 2
    out = [bg] * (out_w * out_h)
    for y in range(height):
        dst = (y + border) * out_w + border
        src = y * width
        out[dst:dst + width] = pixels[src:src + width]
    return out_w, out_h, out


def variants(width: int, height: int, pixels: list[int]) -> dict[str, tuple[int, int, list[int]]]:
    base = {
        "raw": pixels,
        "stretch": stretch(pixels),
        "localnorm": local_normalize(width, height, pixels),
        "stdnorm": local_standardize(width, height, pixels),
        "unsharp": unsharp(width, height, pixels),
        "highpass": highpass(width, height, pixels),
        "gabor": gabor_bank(width, height, pixels),
    }
    out: dict[str, tuple[int, int, list[int]]] = {}
    for name, pix in base.items():
        out[name] = (width, height, pix)
        out[f"{name}-invert"] = (width, height, invert(pix))
        for factor in (2, 3):
            out[f"{name}-scale{factor}n"] = scale_nearest(width, height, pix, factor)
            out[f"{name}-scale{factor}b"] = scale_bilinear(width, height, pix, factor)
        out[f"{name}-border"] = add_border(width, height, pix)
    return out


def normalization_maps(width: int, height: int, pixels: list[int]) -> dict[str, tuple[int, int, list[int]]]:
    stdnorm = local_standardize(width, height, pixels)
    gabor = gabor_bank(width, height, pixels)
    orientations, coherence = orientation_and_coherence(width, height, stdnorm)
    return {
        "normalized": (width, height, stdnorm),
        "gabor": (width, height, gabor),
        "orientation": (width, height, orientation_to_gray(orientations)),
        "coherence": (width, height, coherence_to_gray(coherence)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("captures/preprocessed"))
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument(
        "--mode",
        choices=("variants", "normalize"),
        default="variants",
        help="write all experimental variants or only normalization maps",
    )
    args = parser.parse_args()

    for input_path in args.inputs:
        width, height, pixels = load_image(input_path, args.width, args.height)
        stem_dir = args.output_dir / input_path.stem
        outputs = variants(width, height, pixels)
        if args.mode == "normalize":
            outputs = normalization_maps(width, height, pixels)
        for name, (out_w, out_h, out_pixels) in outputs.items():
            write_pgm(stem_dir / f"{name}.pgm", out_w, out_h, out_pixels)
        print(f"{input_path}: wrote variants to {stem_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
