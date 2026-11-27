"""Preprocessing references for the tiny Gemma 3, Idefics3 and InternVL checkpoints of mk_tiny_siglip_vl.py, the tiny MiniCPM-V 4.6 of mk_tiny_minicpmv.py
(MiniCPMV4_6ImageProcessorPil: the overview, then the llava-uhd slices; "views" as for LFM2-VL, the grid from its "grids") and for LFM2-VL (the real
LiquidAI/LFM2-VL-450M processor: its tiny checkpoint has other token bounds than the 64..256 llama.cpp fixes) and LFM3-VL (the real LiquidAI/LFM3-VL-2B
processor, its remote-code Lfm3VlImageProcessor: torchvision bicubic smart resize; "resized" is the view's size): transformers' image processor
(PIL; LFM2-VL's is torchvision only) on synthetic 8-bit images, value(y, x, c) = (7·x + 3·y + 50·c + (x·y) % 31) % 256 (the formula of the C# test).

Llama 4's (the tiny checkpoint of mk_tiny_llama4_vl.py, 56-pixel tiles) is Llama4ImageProcessor (torchvision only): the best-fit tile canvas of at
most 16 tiles, padded, then the global view; "rows" / "cols" from its aspect_ratios for tiled images.

Usage: python siglip_vl_preprocess_reference.py <model_dir>

InternVL's is GotOcr2ImageProcessorPil with crop_to_patches (the model's dynamic tiling; the tiny checkpoint's preprocessor_config.json turns it
on, the release's -hf config leaves it off).
Writes <model_dir>/reference_preprocess.json: per image size the processor's pixel values (views in its order, channels first) and, for Idefics3,
InternVL (tiled images only) and LFM2-VL, the tile grid (rows, cols); for LFM2-VL also every view's size ("views": [[width, height], ...]), as its views differ in size.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from transformers import AutoImageProcessor

model_dir = sys.argv[1]
model_type = json.load(open(os.path.join(model_dir, "config.json")))["model_type"]
lfm2 = model_type == "lfm2_vl"
lfm3 = model_type == "lfm3_vl"
llama4 = model_type == "llama4"
processor = AutoImageProcessor.from_pretrained(model_dir) if lfm2 or llama4 \
    else AutoImageProcessor.from_pretrained(model_dir, trust_remote_code=True) if lfm3 else AutoImageProcessor.from_pretrained(model_dir, backend="pil")
cases = []
minicpmv = model_type == "minicpmv4_6"
sizes = [(300, 200), (150, 380), (97, 41), (1200, 700), (2000, 300), (640, 1600)] if lfm2 or lfm3 \
    else [(300, 200), (150, 380), (64, 64), (97, 41), (40, 900), (1200, 700), (200, 129), (500, 60)] if minicpmv \
    else [(300, 200), (150, 380), (64, 64), (97, 41), (40, 900), (128, 64)] if model_type == "internvl" \
    else [(300, 200), (150, 380), (56, 56), (97, 41), (40, 900), (112, 56), (20, 30), (1000, 50), (230, 230)] if llama4 else [(300, 200), (150, 380), (64, 64), (97, 41)]
for width, height in sizes:
    y, x = np.mgrid[0:height, 0:width]
    rgb = np.stack([(7 * x + 3 * y + 50 * c + (x * y) % 31) % 256 for c in range(3)], axis=-1).astype(np.uint8)
    if lfm2:
        out = processor(images=[Image.fromarray(rgb)], return_tensors="np", return_row_col_info=True)
        ps = processor.encoder_patch_size
        views, chw = [], []
        for patches, (gh, gw) in zip(np.asarray(out["pixel_values"], dtype=np.float32), np.asarray(out["spatial_shapes"])):
            # The patches (row-major, each flattened (y, x, channel)) back to a channels-first view.
            view = patches[:gh * gw].reshape(gh, gw, ps, ps, 3).transpose(4, 0, 2, 1, 3).reshape(3, gh * ps, gw * ps)
            views.append([int(gw * ps), int(gh * ps)])
            chw.append(view.reshape(-1))
        pixels = np.concatenate(chw)
        case = {"width": width, "height": height, "pixels": [round(float(v), 6) for v in pixels], "views": views,
                "rows": int(np.asarray(out["image_rows"]).reshape(-1)[0]), "cols": int(np.asarray(out["image_cols"]).reshape(-1)[0])}
        cases.append(case)
        print(width, height, views, case["rows"], case["cols"])
        continue
    if lfm3:
        out = processor(images=[Image.fromarray(rgb)], return_tensors="np")
        ps, m, tp = processor.patch_size, processor.merge_size, processor.temporal_patch_size
        _, gh, gw = np.asarray(out["image_grid_thw"])[0].tolist()
        # Qwen2-VL patches (merge-window order, each (channel, frame, row, col)) back to the channels-first view; the frames are equal.
        patches = np.asarray(out["pixel_values"], dtype=np.float32).reshape(gh // m, gw // m, m, m, 3, tp, ps, ps)[:, :, :, :, :, 0]
        view = patches.transpose(4, 0, 2, 5, 1, 3, 6).reshape(3, gh * ps, gw * ps)
        case = {"width": width, "height": height, "pixels": [round(float(v), 6) for v in view.reshape(-1)], "resized": [int(gw * ps), int(gh * ps)]}
        cases.append(case)
        print(width, height, case["resized"])
        continue
    if minicpmv:
        out = processor(images=[Image.fromarray(rgb)], return_tensors="np")
        ps = processor.patch_size
        packed = np.asarray(out["pixel_values"], dtype=np.float32)[0]                        # [C, ps, patches·ps]
        views, chw, offset = [], [], 0
        for gh, gw in np.asarray(out["target_sizes"]).tolist():
            # reshape_by_patch undone: [C, ps, gh·gw·ps] → [C, gh·ps, gw·ps].
            part = packed[:, :, offset * ps:(offset + gh * gw) * ps]
            view = part.reshape(3, ps, gh, gw, ps).transpose(0, 2, 1, 3, 4).reshape(3, gh * ps, gw * ps)
            views.append([int(gw * ps), int(gh * ps)])
            chw.append(view.reshape(-1))
            offset += gh * gw
        rows, cols = out["grids"][0]
        case = {"width": width, "height": height, "pixels": [round(float(v), 6) for v in np.concatenate(chw)], "views": views,
                "rows": int(rows), "cols": int(cols)}
        cases.append(case)
        print(width, height, views, rows, cols)
        continue
    out = processor(images=[Image.fromarray(rgb)], return_tensors="np", return_row_col_info=True) \
        if "Idefics3" in type(processor).__name__ else processor(images=[Image.fromarray(rgb)], return_tensors="pt" if llama4 else "np")
    if llama4:
        # Llama 4's pixel values are bfloat16 tensors (numpy has no bfloat16).
        out = {k: v.float().numpy() for k, v in out.items()}
    pixels = np.asarray(out["pixel_values"], dtype=np.float32).reshape(-1)
    case = {"width": width, "height": height, "pixels": [round(float(v), 6) for v in pixels]}
    if "rows" in out:
        case.update(rows=int(np.asarray(out["rows"]).reshape(-1)[0]), cols=int(np.asarray(out["cols"]).reshape(-1)[0]))
    if llama4 and int(np.prod(np.asarray(out["aspect_ratios"]).reshape(-1))) > 1:
        rows, cols = np.asarray(out["aspect_ratios"]).reshape(-1).tolist()
        case.update(rows=int(rows), cols=int(cols))
    if model_type == "internvl" and int(np.asarray(out["num_patches"]).reshape(-1)[0]) > 1:
        from transformers.models.got_ocr2.image_processing_pil_got_ocr2 import get_optimal_tiled_canvas
        size = processor.size
        cols, rows = get_optimal_tiled_canvas((height, width), (size["height"], size["width"]), processor.min_patches, processor.max_patches)
        case.update(rows=int(rows), cols=int(cols))
    cases.append(case)
    print(width, height, pixels.shape, case.get("rows"), case.get("cols"))

with open(os.path.join(model_dir, "reference_preprocess.json"), "w") as f:
    json.dump({"cases": cases}, f)
