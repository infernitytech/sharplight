"""SHA-256 of torchvision's antialiased uint8 resizes for TorchvisionResizeTests (issue #1846).

Run from the repository root on an x86 CPU with AVX2 (torchvision takes its native uint8 bilinear path only there; bicubic always):
python3 tests/Sharplight.Vision.Tests/tools/torchvision_resize_hashes.py
Measured with torch 2.8.0 / torchvision 0.23.0. Sources as in pillow_resize_hashes.py (shapes crop, synthetic gradient with hashed noise).
"""
import hashlib
import sys
from pathlib import Path

import torch
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from pillow_resize_hashes import source  # noqa: E402

FILTERS = {"bilinear": InterpolationMode.BILINEAR, "bicubic": InterpolationMode.BICUBIC}
CASES = [
    ("shapes", 317, 211, 224, 224, "bicubic"),
    ("shapes", 317, 211, 300, 50, "bilinear"),
    ("shapes", 317, 211, 317, 97, "bicubic"),
    ("shapes", 317, 211, 512, 389, "bilinear"),
    ("shapes", 317, 211, 448, 211, "bicubic"),
    ("synthetic", 640, 480, 224, 224, "bicubic"),
    ("synthetic", 640, 480, 213, 480, "bilinear"),
    ("synthetic", 97, 61, 251, 173, "bicubic"),
    ("synthetic", 97, 61, 33, 19, "bilinear"),
    ("synthetic", 97, 61, 45, 200, "bicubic"),
    ("synthetic", 1280, 720, 588, 336, "bicubic"),
]

assert "AVX2" in torch.backends.cpu.get_cpu_capability(), "torchvision's uint8 bilinear needs AVX2"
for kind, w, h, dw, dh, f in CASES:
    image = torch.from_numpy(source(kind, w, h)).permute(2, 0, 1)
    out = F.resize(image, [dh, dw], interpolation=FILTERS[f], antialias=True)
    assert out.dtype == torch.uint8
    data = out.permute(1, 2, 0).contiguous().numpy().tobytes()
    print(f'    [InlineData("{kind}", {w}, {h}, {dw}, {dh}, ImageResampleFilter.{f.capitalize()}, "{hashlib.sha256(data).hexdigest()}")]')
