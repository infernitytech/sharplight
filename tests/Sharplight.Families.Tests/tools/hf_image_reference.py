"""Image references for tiny Qwen-VL, PaddleOCR-VL, GLM-4.1V, HunyuanOCR and LFM3-VL checkpoints from Hugging Face transformers (fp32).

Usage: python hf_image_reference.py <model_dir> [<width> <height>] [--new-tokens N]

Inkling 2 Small (inkling2; tiny-random-inkling2-small-vl, 96x64, 16 new tokens): pixel_values are one patch*merge square block per language model
token (raster order), image_grid_thw counts tokens; the prompt is "Describe this image: <|unused_200054|> What is it?" (one placeholder, expanded to
one per token); the greedy continuation is plain argmax over full forward passes (generate() must agree) and the min top-2 margin is printed.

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
if config.model_type == "inkling2":
    # Inkling 2 Small (float32, eager attention): pixel_values are [LM tokens, patch*merge, patch*merge, C], one block per token in raster order
    # of the tokens; image_grid_thw counts LM tokens; the prompt holds one placeholder, the input is expanded to one per token.
    for sub in (config, config.text_config, config.vision_config):
        sub._attn_implementation = "eager"
    model = transformers.Inkling2ForConditionalGeneration.from_pretrained(model_dir, config=config, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    block = config.vision_config.patch_size * config.vision_config.spatial_merge_size
    gh, gw = height // block, width // block
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    image = np.stack([np.sin(0.031 * x + 0.017 * (c + 1) * y + 0.5 * c) for c in range(3)], axis=-1).astype(np.float32)   # [H, W, C]
    blocks = image.reshape(gh, block, gw, block, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, block, block, 3)
    pixel_values = torch.from_numpy(np.ascontiguousarray(blocks))
    grid = torch.tensor([[1, gh, gw]])
    tokens = gh * gw
    placeholder = "<|unused_200054|>"
    pad = tokenizer.convert_tokens_to_ids(placeholder)
    assert pad == config.image_token_id
    prompt_ids = tokenizer("Describe this image: %s What is it?" % placeholder, add_special_tokens=False).input_ids
    assert prompt_ids.count(pad) == 1
    expanded = []
    for t in prompt_ids:
        expanded.extend([pad] * tokens if t == pad else [t])
    input_ids = torch.tensor([expanded])
    with torch.no_grad():
        embeddings = torch.cat(model.model.get_image_features(pixel_values, grid).pooler_output)
        assert embeddings.shape[0] == tokens
        logits = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grid).logits[0, -1]
        top = torch.topk(logits, 10)
        # The image must matter: another image (inverted) and zeroed image embeddings.
        other = model(input_ids=input_ids, pixel_values=-pixel_values, image_grid_thw=grid).logits[0, -1]
        zero_embeds = model.model.get_input_embeddings()(input_ids)
        zero_embeds[input_ids == pad] = 0
        zeroed = model(inputs_embeds=zero_embeds).logits[0, -1]
        print("max |logit diff| inverted image: %.4f, zeroed image embeddings: %.4f (top-10 logit spread %.4f)" % (
            (logits - other).abs().max(), (logits - zeroed).abs().max(), top.values[0] - top.values[-1]))
        # Plain greedy by full forward passes, which generate() must agree with.
        ids, generated, margins = input_ids, [], []
        for _ in range(new_tokens):
            row = model(input_ids=ids, pixel_values=pixel_values, image_grid_thw=grid).logits[0, -1]
            t2 = torch.topk(row, 2)
            margins.append(float(t2.values[0] - t2.values[1]))
            generated.append(int(t2.indices[0]))
            ids = torch.cat([ids, t2.indices[:1].view(1, 1)], dim=1)
        cached = model.generate(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grid, max_new_tokens=new_tokens, do_sample=False,
                                min_new_tokens=new_tokens)[0, input_ids.shape[1]:].tolist()
    assert cached == generated, (cached, generated)
    print("min top-2 margin: %.5f" % min(margins))
    with open(os.path.join(model_dir, "reference_image.json"), "w") as f:
        json.dump({"width": width, "height": height, "prompt_ids": prompt_ids, "image_tokens": tokens,
                   "embeddings": [round(v, 7) for v in embeddings.reshape(-1).tolist()],
                   "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()], "greedy": generated}, f)
    print("top", list(zip(top.indices.tolist(), [round(v, 5) for v in top.values.tolist()]))[:5])
    print("greedy", generated)
    sys.exit(0)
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
