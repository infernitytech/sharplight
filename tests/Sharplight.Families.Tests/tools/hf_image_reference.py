"""Image references for tiny Qwen-VL, PaddleOCR-VL, GLM-4.1V, HunyuanOCR and LFM3-VL checkpoints from Hugging Face transformers (fp32).

Usage: python hf_image_reference.py <model_dir> [<width> <height>] [--new-tokens N]

Feeds a synthetic, already normalized image (value(y, x, c) = sin(0.031·x + 0.017·(c + 1)·y + 0.5·c), the same formula as the C# tests)
straight into the vision tower, bypassing resizing and normalization, so that only the tower and the language model are compared. Writes
<model_dir>/reference_image.json with the merged-token embeddings, the top-10 logits of the last prompt row of
"<|im_start|>user\\n<|vision_start|><|image_pad|><|vision_end|>Describe this image.<|im_end|>\\n<|im_start|>assistant\\n" and the greedy
continuation. "prompt_ids" holds one <|image_pad|> placeholder per image (the runtime expands it). LFM3-VL (lfm3_vl: Qwen2-VL-style pixel values,
convolution layers rasterize them per frame) uses its own chat format with the <|image|> placeholder.
"""
import json
import os
import sys

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

args = [a for a in sys.argv[1:] if not a.startswith("--")]
model_dir = args[0]
width, height = (int(args[1]), int(args[2])) if len(args) >= 3 else (280, 168)
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 16

config = AutoConfig.from_pretrained(model_dir)
model = getattr(transformers, config.architectures[0]).from_pretrained(model_dir, dtype=torch.float32).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir)
vc = config.vision_config
paddle = config.model_type == "paddleocr_vl"   # SigLIP tower fed in raster order, projector merges; its own placeholder
hunyuan = config.model_type == "hunyuan_vl"    # raster-order patches, perceiver with newline column and begin / end rows
ps, m, tp = vc.patch_size, vc.spatial_merge_size, getattr(vc, "temporal_patch_size", 1)

y, x = np.mgrid[0:height, 0:width].astype(np.float64)
image = np.stack([np.sin(0.031 * x + 0.017 * (c + 1) * y + 0.5 * c) for c in range(3)], axis=0).astype(np.float32)   # [C, H, W]
gh, gw = height // ps, width // ps
frames = np.repeat(image[None], tp, axis=0)                                                           # [T, C, H, W]
patches = frames.reshape(1, tp, 3, gh // m, m, ps, gw // m, m, ps).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
pixel_values = torch.from_numpy(np.ascontiguousarray(patches).reshape(gh * gw, 3 * tp * ps * ps))
if paddle:
    raster = image.reshape(3, gh, ps, gw, ps).transpose(1, 3, 0, 2, 4)                                # [gh, gw, C, ps, ps]
    pixel_values = torch.from_numpy(np.ascontiguousarray(raster).reshape(gh * gw, 3, ps, ps))
if hunyuan:
    raster = image.reshape(3, gh, ps, gw, ps).transpose(1, 3, 0, 2, 4)                                # [gh, gw, C, ps, ps]
    pixel_values = torch.from_numpy(np.ascontiguousarray(raster).reshape(gh * gw, 3 * ps * ps))
grid = torch.tensor([[1, gh, gw]])
tokens = gh * gw // (m * m)
if hunyuan:
    tokens = (gh // m) * (gw // m + 1) + 2

with torch.no_grad():
    if hunyuan:
        embeddings = torch.cat(model.model.get_image_features(pixel_values, grid).pooler_output)
        placeholder = "<｜hy_place▁holder▁no▁102｜>"
        text = "<｜hy_begin▁of▁sentence｜><｜hy_place▁holder▁no▁100｜><｜hy_place▁holder▁no▁102｜><｜hy_place▁holder▁no▁101｜>Describe this image.<｜hy_User｜>"
    elif config.model_type == "lfm3_vl":
        embeddings = torch.cat(model.model.get_image_features(pixel_values, grid).pooler_output)
        placeholder = "<|image|>"
        text = "<|startoftext|><|im_start|>user\n<|vision_start|><|image|><|vision_end|>Describe this image.<|im_end|>\n<|im_start|>assistant\n"
    elif paddle:
        embeddings = torch.cat(model.model.get_image_features(pixel_values, grid).pooler_output)
        placeholder = "<|IMAGE_PLACEHOLDER|>"
        text = "User: <|IMAGE_PLACEHOLDER|>Describe this image.\nAssistant: "
    else:
        out = model.model.visual(pixel_values, grid_thw=grid)
        embeddings = out.pooler_output if hasattr(out, "pooler_output") else out
        if config.model_type == "glm4v":
            placeholder = "<|image|>"
            text = "[gMASK]<sop><|user|>\n<|begin_of_image|><|image|><|end_of_image|>Describe this image.<|assistant|>\n"
        else:
            placeholder = "<|image_pad|>"
            text = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this image.<|im_end|>\n<|im_start|>assistant\n"
    pad = tokenizer.convert_tokens_to_ids(placeholder)
    prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
    expanded = []
    for t in prompt_ids:
        expanded.extend([pad] * tokens if t == pad else [t])
    input_ids = torch.tensor([expanded])
    # Token types, 1 = image row (the processors return them as mm_token_type_ids; LFM3-VL takes none).
    mm = {} if config.model_type == "lfm3_vl" else {"mm_token_type_ids": (input_ids == pad).long()}
    logits = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grid, **mm).logits[0, -1]
    top = torch.topk(logits, 10)
    generated = model.generate(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grid, **mm, max_new_tokens=new_tokens, do_sample=False,
                               min_new_tokens=new_tokens)[0, input_ids.shape[1]:].tolist()

result = {
    "width": width, "height": height, "prompt_ids": prompt_ids, "image_tokens": tokens,
    "embeddings": [round(v, 7) for v in embeddings.reshape(-1).tolist()],
    "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()], "greedy": generated,
}
with open(os.path.join(model_dir, "reference_image.json"), "w") as f:
    json.dump(result, f)
print("top", list(zip(result["top_ids"], result["top_logits"]))[:5])
print("greedy", generated)
