#!/usr/bin/env python3
"""Writes JPEG decoder fixtures with Pillow reference decodes (#2296).

For every case it writes `<name>.jpg` and `<name>.png` into tests/Sharplight.ImageCodecs.Tests/Fixtures/jpeg/, where the PNG is
`Image.open(jpg)` as decoded by Pillow (libjpeg-turbo: islow IDCT, fancy upsampling), converted to RGB or kept gray. Cases cover the
4:4:4 / 4:2:2 / 4:2:0 chroma subsamplings, progressive scans, grayscale, restart intervals and sizes that are not a multiple of the
MCU (edge upsampling). `Sharplight.ImageCodecs.Tests` (PillowFixtureTests) decodes them through SkiaSharp and compares exactly.

Usage (in a venv with Pillow and numpy, never the system Python):
    python -I tools/gen-jpeg-tests.py
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "Sharplight.ImageCodecs.Tests", "Fixtures", "jpeg")


def synthetic(width, height, seed, noise=24):
    """Gradients + a hard edge + noise, deterministic."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    r = 255 * x / max(width - 1, 1)
    g = 255 * y / max(height - 1, 1)
    b = 128 + 100 * np.sin((x + 2 * y) / 5.0)
    img = np.stack([r, g, b], axis=-1)
    img[(x > width / 3) & (x < width / 2)] = [250, 20, 30]
    img += rng.normal(0, noise, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []
    for width, height in [(64, 48), (37, 23), (131, 77)]:
        image = synthetic(width, height, width)
        for subsampling, name in [(0, "444"), (1, "422"), (2, "420")]:
            cases.append((f"baseline-{name}-{width}x{height}", image, dict(quality=85, subsampling=subsampling)))
        cases.append((f"progressive-{width}x{height}", image, dict(quality=80, progressive=True)))
        cases.append((f"gray-{width}x{height}", image.convert("L"), dict(quality=90)))
    cases.append(("restart-q50-96x64", synthetic(96, 64, 7), dict(quality=50, restart_marker_blocks=2)))
    cases.append(("q100-1x1", synthetic(1, 1, 3), dict(quality=100)))
    for name, image, options in cases:
        path = os.path.join(OUT, name + ".jpg")
        image.save(path, **options)
        decoded = Image.open(path)
        decoded = decoded if decoded.mode == "L" else decoded.convert("RGB")
        decoded.save(os.path.join(OUT, name + ".png"))
    print(f"{len(cases)} fixtures in {OUT}")


if __name__ == "__main__":
    main()
