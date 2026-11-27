"""Tower references of the tiny Kimi checkpoints from PNG files (issue #131), for Sharplight.Vision.Tests' KimiVisionTests.

    python kimi_vision_reference.py <hf/tiny-random-kimi-k25-vl> [<patch limit>]

Writes test images to the model directory (kimi-<w>x<h>.png: a smooth RGB pattern) and, for each, hf-kimi-<w>x<h>[-limit<P>].bin: transformers'
native kimi_k25 tower and projector (float32) on the pixels of MoonViT's processor, i.e. navit_resize_image (the scale min(1, √(P / (⌊w/14⌋·⌊h/14⌋)),
512·14 / w, 512·14 / h), sides truncated), PIL's bicubic resize, black padding on the right and bottom to whole 28-pixel units and (x / 255 − 0.5) / 0.5
(kimi_k25_vision_processing.py / media_utils.py of moonshotai/Kimi-K2.5). P is the patch limit (default 16384, the release's in_patch_limit).
Format: int32 rows, int32 width, rows × width float32 (as mtmd_image_embeddings.c writes llama.cpp's).
"""
import math, os, sys

import numpy as np
import torch
from PIL import Image

model_dir = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
SIZES = [(112, 112), (140, 84), (130, 75), (300, 200)]


def navit_resize_image(width, height, patch_size, merge_kernel_size, in_patch_limit, patch_limit_on_one_side):
    s1 = math.sqrt(in_patch_limit / (max(1.0, width // patch_size) * max(1.0, height // patch_size)))
    s2 = patch_limit_on_one_side * patch_size / width
    s3 = patch_limit_on_one_side * patch_size / height
    scale = min(1.0, s1, s2, s3)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    new_w = min(new_w, patch_limit_on_one_side * patch_size)
    new_h = min(new_h, patch_limit_on_one_side * patch_size)
    factor = merge_kernel_size * patch_size
    return new_w, new_h, (factor - new_w % factor) % factor, (factor - new_h % factor) % factor


def write(path, rows):
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    with open(path, "wb") as f:
        np.array(rows.shape, dtype=np.int32).tofile(f)
        rows.tofile(f)


from transformers import Kimi_K25ForConditionalGeneration
model = Kimi_K25ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").eval()
for w, h in SIZES:
    png = os.path.join(model_dir, f"kimi-{w}x{h}.png")
    y, x = np.mgrid[0:h, 0:w]
    Image.fromarray(np.stack([127 + 120 * np.sin(0.05 * x + 0.03 * (c + 1) * y + c) for c in range(3)], -1).astype(np.uint8)).save(png)
    image = Image.open(png).convert("RGB")
    nw, nh, pw, ph = navit_resize_image(w, h, 14, 2, limit, 512)
    pixels = np.asarray(image.resize((nw, nh), resample=Image.Resampling.BICUBIC))
    pixels = np.pad(pixels, ((0, ph), (0, pw), (0, 0)), mode="constant", constant_values=0).astype(np.float32) / 255
    pixels = (pixels - 0.5) / 0.5
    H, W = pixels.shape[:2]
    gh, gw = H // 14, W // 14
    pv = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4)).reshape(gh * gw, 3, 14, 14))
    with torch.no_grad():
        rows = torch.cat(list(model.model.get_image_features(pv, torch.tensor([[1, gh, gw]])).pooler_output)).numpy()
    suffix = "" if limit == 16384 else f"-limit{limit}"
    write(os.path.join(model_dir, f"hf-kimi-{w}x{h}{suffix}.bin"), rows)
    print(f"{w}x{h} -> {nw}x{nh} + pad {pw}x{ph}: {rows.shape[0]} rows")
