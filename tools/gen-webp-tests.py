#!/usr/bin/env python3
"""Writes WebP decoder fixtures with Pillow reference decodes.

For every case it writes `<name>.webp` and `<name>.png` into tests/Sharplight.ImageCodecs.Tests/Fixtures/webp/, where the PNG is
`Image.open(webp).convert("RGB")` as decoded by Pillow (libwebp). Lossy cases cover qualities, encoder methods, simple/strong loop
filters, sharpness, segments and multiple token partitions; the encoder options Pillow does not expose are set through ctypes on the
libwebp that Pillow bundles. Lossless cases cover the transforms, the color cache and palette pixel bundling. Extended files cover
ALPH + VP8, VP8L with alpha, and animations (including a first frame that does not cover the canvas).

Usage (in a venv with Pillow 12 and numpy, never the system Python):
    python -I tools/gen-webp-tests.py [--onnx-sample /tmp/webp.bin] [--raw-dir DIR]

--raw-dir additionally writes `<name>.rgb` (width and height as little-endian int32, then RGB bytes) for scratch test drivers.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import io
import os
import struct

import numpy as np
import PIL
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "Sharplight.ImageCodecs.Tests", "Fixtures", "webp")
ENCODER_ABI_VERSION = 0x020F


def synthetic(width, height, seed, noise=24, channels=3):
    """Gradients + a few hard edges + noise, deterministic."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    r = 255 * x / max(width - 1, 1)
    g = 255 * y / max(height - 1, 1)
    b = 128 + 100 * np.sin((x + 2 * y) / 5.0)
    img = np.stack([r, g, b], axis=-1)
    img[(x > width / 3) & (x < width / 2)] = [250, 20, 30]
    img[((x - width * 0.7) ** 2 + (y - height * 0.6) ** 2) < (min(width, height) * 0.2) ** 2] = [10, 200, 240]
    img += rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if channels == 4:
        alpha = np.clip(255 * (x + y) / max(width + height - 2, 1), 0, 255).astype(np.uint8)
        alpha[: height // 3, : width // 3] = 0
        img = np.dstack([img, alpha])
    return img


def palette_image(width, height, colors, seed):
    rng = np.random.default_rng(seed)
    pal = rng.integers(0, 256, (colors, 3), dtype=np.uint8)
    y, x = np.mgrid[0:height, 0:width]
    idx = ((x // 3) + (y // 2) * 7 + rng.integers(0, 2, (height, width))) % colors
    return pal[idx]


def pillow_encode(img, **options):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "WEBP", **options)
    return buf.getvalue()


def pillow_encode_animation(frames, **options):
    buf = io.BytesIO()
    images = [Image.fromarray(f) for f in frames]
    images[0].save(buf, "WEBP", save_all=True, append_images=images[1:], duration=100, **options)
    return buf.getvalue()


class Libwebp:
    """ctypes access to the libwebp Pillow bundles, for encoder options Pillow does not expose."""

    def __init__(self):
        libs = os.path.join(os.path.dirname(os.path.dirname(PIL.__file__)), "pillow.libs")
        candidates = sorted(glob.glob(os.path.join(libs, "libwebp-*.so*")))
        if not candidates:
            raise RuntimeError(f"bundled libwebp not found in {libs}")
        self.lib = ctypes.CDLL(candidates[0])
        self.lib.WebPConfigInitInternal.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int]
        self.lib.WebPPictureInitInternal.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.WebPPictureImportRGB.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.WebPEncode.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.WebPPictureFree.argtypes = [ctypes.c_void_p]
        self.lib.WebPMemoryWriterInit.argtypes = [ctypes.c_void_p]
        self.lib.WebPMemoryWriterClear.argtypes = [ctypes.c_void_p]

    # Field order of struct WebPConfig (all 4-byte int/float members).
    CONFIG_FIELDS = [
        "lossless", "quality", "method", "image_hint", "target_size", "target_PSNR", "segments", "sns_strength",
        "filter_strength", "filter_sharpness", "filter_type", "autofilter", "alpha_compression", "alpha_filtering",
        "alpha_quality", "pass", "show_compressed", "preprocessing", "partitions", "partition_limit",
        "emulate_jpeg_size", "thread_level", "low_memory", "near_lossless", "exact", "use_delta_palette",
        "use_sharp_yuv", "qmin", "qmax",
    ]

    def encode_lossy(self, img, quality, **fields):
        config = ctypes.create_string_buffer(512)
        if not self.lib.WebPConfigInitInternal(config, 0, ctypes.c_float(quality), ENCODER_ABI_VERSION):
            raise RuntimeError("WebPConfigInit failed")
        for name, value in fields.items():
            offset = 4 * self.CONFIG_FIELDS.index(name)
            fmt = "<f" if name in ("quality", "target_PSNR") else "<i"
            struct.pack_into(fmt, config, offset, value)
        picture = ctypes.create_string_buffer(1024)
        writer = ctypes.create_string_buffer(64)
        if not self.lib.WebPPictureInitInternal(picture, ENCODER_ABI_VERSION):
            raise RuntimeError("WebPPictureInit failed")
        height, width, _ = img.shape
        struct.pack_into("<ii", picture, 8, width, height)
        rgb = np.ascontiguousarray(img).tobytes()
        if not self.lib.WebPPictureImportRGB(picture, rgb, width * 3):
            raise RuntimeError("WebPPictureImportRGB failed")
        self.lib.WebPMemoryWriterInit(writer)
        write_fn = ctypes.cast(self.lib.WebPMemoryWrite, ctypes.c_void_p).value
        struct.pack_into("<QQ", picture, 96, write_fn, ctypes.addressof(writer))  # writer, custom_ptr
        ok = self.lib.WebPEncode(config, picture)
        mem, size = struct.unpack_from("<QQ", writer, 0)
        data = ctypes.string_at(mem, size) if ok else None
        self.lib.WebPMemoryWriterClear(writer)
        self.lib.WebPPictureFree(picture)
        if data is None:
            raise RuntimeError("WebPEncode failed")
        return data


def chunk(fourcc, payload):
    data = fourcc + struct.pack("<I", len(payload)) + payload
    return data + (b"\0" if len(payload) & 1 else b"")


def riff_chunks(webp):
    """Chunks of a simple-format file (after the RIFF header)."""
    pos, out = 12, []
    while pos + 8 <= len(webp):
        fourcc, size = webp[pos:pos + 4], struct.unpack_from("<I", webp, pos + 4)[0]
        out.append((fourcc, webp[pos + 8:pos + 8 + size]))
        pos += 8 + size + (size & 1)
    return out


def offset_animation(frame_webp, frame_w, frame_h, canvas_w, canvas_h, x, y):
    """Wraps a simple still file as the single ANMF frame of an animation at offset (x, y) (both even)."""
    u24 = lambda v: struct.pack("<I", v)[:3]
    vp8x = bytes([0x02 | 0x10, 0, 0, 0]) + u24(canvas_w - 1) + u24(canvas_h - 1)
    anim = struct.pack("<IH", 0xFF404040, 0)
    frame_data = b"".join(chunk(f, p) for f, p in riff_chunks(frame_webp))
    anmf = u24(x // 2) + u24(y // 2) + u24(frame_w - 1) + u24(frame_h - 1) + u24(100) + bytes([0])
    body = b"WEBP" + chunk(b"VP8X", vp8x) + chunk(b"ANIM", anim) + chunk(b"ANMF", anmf + frame_data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def build_cases(onnx_sample):
    lib = Libwebp()
    cases = {}
    # Lossy, through Pillow.
    cases["lossy-q80-32x32"] = pillow_encode(synthetic(32, 32, 1), quality=80)
    cases["lossy-q1-17x23"] = pillow_encode(synthetic(17, 23, 2), quality=1)
    cases["lossy-q50-7x5"] = pillow_encode(synthetic(7, 5, 3), quality=50)
    cases["lossy-q100-64x48"] = pillow_encode(synthetic(64, 48, 4, noise=8), quality=100)
    cases["lossy-1x1"] = pillow_encode(synthetic(1, 1, 5), quality=75)
    for method in (0, 3, 6):
        cases[f"lossy-m{method}-100x37"] = pillow_encode(synthetic(100, 37, 6 + method), quality=70, method=method)
    # Lossy, through ctypes (loop-filter, segment and partition variations).
    cases["lossy-simple-filter-33x31"] = lib.encode_lossy(synthetic(33, 31, 10), 40, filter_type=0, filter_strength=60)
    cases["lossy-sharpness6-40x24"] = lib.encode_lossy(synthetic(40, 24, 11), 30, filter_sharpness=6, filter_strength=90)
    cases["lossy-nofilter-24x18"] = lib.encode_lossy(synthetic(24, 18, 12), 60, filter_strength=0)
    cases["lossy-1segment-48x16"] = lib.encode_lossy(synthetic(48, 16, 13), 20, segments=1)
    cases["lossy-partitions-160x120"] = lib.encode_lossy(synthetic(160, 120, 14, noise=10), 75, partitions=3, segments=4, sns_strength=100)
    # Lossy with alpha (VP8X + ALPH + VP8).
    cases["lossy-alpha-33x21"] = pillow_encode(synthetic(33, 21, 15, channels=4), quality=70)
    # Lossless.
    cases["lossless-q0-m0-31x17"] = pillow_encode(synthetic(31, 17, 20), lossless=True, quality=0, method=0)
    cases["lossless-q50-m3-64x48"] = pillow_encode(synthetic(64, 48, 21, noise=6), lossless=True, quality=50, method=3)
    cases["lossless-q100-m6-45x30"] = pillow_encode(synthetic(45, 30, 22, noise=3), lossless=True, quality=100, method=6)
    cases["lossless-1x1"] = pillow_encode(synthetic(1, 1, 23), lossless=True)
    cases["lossless-alpha-23x19"] = pillow_encode(synthetic(23, 19, 24, channels=4), lossless=True, exact=True)
    for colors in (2, 4, 16, 200):
        cases[f"lossless-palette{colors}-37x13"] = pillow_encode(palette_image(37, 13, colors, 30 + colors), lossless=True)
    # Animations: first frame of a two-frame file, and a frame placed inside a larger canvas.
    frames = [synthetic(20, 14, 40), synthetic(20, 14, 41)]
    cases["anim-lossy-20x14"] = pillow_encode_animation(frames, quality=60)
    small = synthetic(11, 9, 42)
    cases["anim-offset-24x20"] = offset_animation(pillow_encode(small, lossless=True), 11, 9, 24, 20, 6, 4)
    with open(onnx_sample, "rb") as f:
        cases["onnx-conformance-rgb"] = f.read()
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx-sample", default="/tmp/webp.bin", help="WebP image of the ONNX image-decoder conformance test")
    parser.add_argument("--raw-dir", help="also write raw RGB references here")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.raw_dir:
        os.makedirs(args.raw_dir, exist_ok=True)
    total = 0
    for name, data in build_cases(args.onnx_sample).items():
        rgb = Image.open(io.BytesIO(data)).convert("RGB")
        webp_path = os.path.join(OUT, name + ".webp")
        with open(webp_path, "wb") as f:
            f.write(data)
        png_path = os.path.join(OUT, name + ".png")
        rgb.save(png_path, optimize=True)
        total += len(data) + os.path.getsize(png_path)
        if args.raw_dir:
            with open(os.path.join(args.raw_dir, name + ".rgb"), "wb") as f:
                f.write(struct.pack("<ii", rgb.width, rgb.height) + rgb.tobytes())
        print(f"{name}: {rgb.width}x{rgb.height}, {len(data)} bytes")
    print(f"total {total} bytes")


if __name__ == "__main__":
    main()
