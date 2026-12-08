"""SHA-256 of Pillow's 8-bit resizes for PillowResizeTests (issue #1808).

Run from the repository root: python3 tests/Sharplight.Vision.Tests/tools/pillow_resize_hashes.py [--dump DIR]
Sources: the top-left crop of Fixtures/shapes_320x320.rgb and a synthetic gradient with hashed noise (PillowResizeTests.Synthetic).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

FILTERS = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}
CASES = [
    ("shapes", 317, 211, 224, 224, "bicubic"),
    ("shapes", 317, 211, 300, 50, "bilinear"),
    ("shapes", 317, 211, 317, 97, "bicubic"),
    ("shapes", 317, 211, 640, 7, "lanczos"),
    ("shapes", 317, 211, 512, 389, "bilinear"),
    ("synthetic", 640, 480, 224, 224, "bicubic"),
    ("synthetic", 640, 480, 213, 480, "bilinear"),
    ("synthetic", 97, 61, 251, 173, "lanczos"),
    ("synthetic", 97, 61, 33, 19, "lanczos"),
    ("synthetic", 97, 61, 45, 200, "bicubic"),
]


def source(kind, w, h):
    if kind == "shapes":
        rgb = np.fromfile(Path(__file__).parent.parent / "Fixtures" / "shapes_320x320.rgb", np.uint8).reshape(320, 320, 3)
        return rgb[:h, :w].copy()
    y, x, c = np.meshgrid(np.arange(h, dtype=np.uint32), np.arange(w, dtype=np.uint32), np.arange(3, dtype=np.uint32), indexing="ij")
    hashed = (x * np.uint32(73856093)) ^ (y * np.uint32(19349663)) ^ (c * np.uint32(83492791))
    return ((x * 2 + y * 3 + c * 40 + (hashed >> 27)) & 255).astype(np.uint8)


if __name__ == "__main__":
    dump = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--dump" else None
    for kind, w, h, dw, dh, f in CASES:
        out = np.asarray(Image.fromarray(source(kind, w, h)).resize((dw, dh), FILTERS[f])).tobytes()
        if dump:
            (dump / f"{kind}_{w}x{h}_{dw}x{dh}_{f}.rgb").write_bytes(out)
        print(f'    [InlineData("{kind}", {w}, {h}, {dw}, {dh}, ImageResampleFilter.{f.capitalize()}, "{hashlib.sha256(out).hexdigest()}")]')
