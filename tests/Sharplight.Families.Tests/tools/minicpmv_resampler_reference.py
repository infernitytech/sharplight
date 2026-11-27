"""Reference for the tiny MiniCPM-V perceiver-resampler checkpoints (mk_tiny_minicpmv_resampler.py) from openbmb's remote code (float32, CPU).

Usage: python minicpmv_resampler_reference.py <model_dir> [--new-tokens N]

Runs the release's own code (trust_remote_code), so run it sandboxed like the generator. The image is siglip_vl_reference.py's MiniCPM-V layout:
an overview holding the negated sine pattern, then the slices of a 2×1 grid cut from the sine image of the whole canvas, NaViT-packed as
MiniCPMVImageProcessor.reshape_by_patch does, with their patch grids as tgt_sizes. MiniCPM-V 4.5's views differ in size (overview 112×70, slices
84×112); MiniCPM-Llama3-V 2.5's are all 112×84, as its batched tower attends over the padding of smaller views (the remote code's patch mask
covers whole rows) and reads every packed view as one row of patches. The prompt is the processor's: 4.5 with <image_id>0</image_id> and every
slice in <slice> … </slice>, 2.5 with all slices in one <slice> block and each in <image> … </image>; the image rows hold <unk>.
llama.cpp's legacy converter stores the patch-embedding kernel in f16 whatever the output type, so the reference rounds it too.
Writes <model_dir>/reference_image.json (the keys TinyQwenVlImageTests reads).
"""
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

model_dir = sys.argv[1]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 16
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
config = model.config
v25 = config.vision_config.model_type.startswith("idefics2")   # Idefics2VisionConfig: "idefics2_vision"


def sine(width, height):
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([np.sin(0.031 * x + 0.017 * (c + 1) * y + 0.5 * c) for c in range(3)], axis=0).astype(np.float32)   # [C, H, W]


def buckets_match(n, side):
    """torch.bucketize of NaViT's fractional coordinates equals ⌊side·i/n⌋ (llama.cpp's and the engine's buckets) except at exact ties."""
    boundaries = torch.arange(1 / side, 1.0, 1 / side)
    got = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / n), boundaries, right=True).tolist()
    return got == [side * i // n for i in range(n)]


ps = config.vision_config.patch_size
side = config.vision_config.image_size // ps
if v25:
    (ow, oh), (sw, sh) = (112, 84), (112, 84)
else:
    (ow, oh), (sw, sh) = (112, 70), (84, 112)
columns, rows = 2, 1
for w, h in ((ow, oh), (sw, sh)):
    for n in ((w // ps) * (h // ps),) if v25 else (w // ps, h // ps):
        assert buckets_match(n, side), f"bucket tie at {n} patches"

with torch.no_grad():
    w = model.vpm.embeddings.patch_embedding.weight
    w.copy_(w.half().float())
    canvas = sine(columns * sw, rows * sh)
    views = [-sine(ow, oh)] + [canvas[:, r * sh:(r + 1) * sh, c * sw:(c + 1) * sw] for r in range(rows) for c in range(columns)]
    # reshape_by_patch: [C, ps, patches·ps] per view.
    packed = [torch.from_numpy(np.ascontiguousarray(v.reshape(3, v.shape[1] // ps, ps, v.shape[2] // ps, ps).transpose(0, 2, 1, 3, 4).reshape(3, ps, -1)))
              for v in views]
    tgt_sizes = torch.tensor([[v.shape[1] // ps, v.shape[2] // ps] for v in views], dtype=torch.int32)

    q = config.query_num
    if v25:
        text = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n<unk>\nDescribe this image.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        image = "<image>" + "<unk>" * q + "</image><slice>" + "\n".join(
            "".join("<image>" + "<unk>" * q + "</image>" for _ in range(columns)) for _ in range(rows)) + "</slice>"
    else:
        text = "<|im_start|>user\n<unk>\nDescribe this image.<|im_end|>\n<|im_start|>assistant\n"
        image = "<image_id>0</image_id><image>" + "<unk>" * q + "</image>" + "\n".join(
            "".join("<slice>" + "<unk>" * q + "</slice>" for _ in range(columns)) for _ in range(rows))
    prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
    expanded = tokenizer(text.replace("<unk>", image), add_special_tokens=False).input_ids
    unk = tokenizer.convert_tokens_to_ids("<unk>")
    assert prompt_ids.count(unk) == 1 and expanded.count(unk) == q * len(views)
    # image_bound: the runs of image rows.
    bounds, start = [], None
    for i, t in enumerate(expanded + [-1]):
        if t == unk and start is None:
            start = i
        elif t != unk and start is not None:
            bounds.append([start, i])
            start = None

    def forward(ids):
        data = {"input_ids": torch.tensor([ids]), "pixel_values": [packed], "tgt_sizes": [tgt_sizes], "image_bound": [torch.tensor(bounds)]}
        embeds, hidden = model.get_vllm_embedding(data)
        return model.llm(inputs_embeds=embeds).logits[0, -1], hidden

    logits, hidden = forward(expanded)
    embeddings = torch.cat([h.reshape(-1, h.shape[-1]) for h in hidden])
    top = torch.topk(logits, 10)
    ids = list(expanded)
    generated = []
    next_id = int(torch.argmax(logits))
    for _ in range(new_tokens):
        generated.append(next_id)
        ids.append(next_id)
        next_id = int(torch.argmax(forward(ids)[0]))

result = {
    "width": columns * sw, "height": rows * sh, "tile_columns": columns, "tile_rows": rows, "overview_width": ow, "overview_height": oh,
    "expanded_ids": expanded, "prompt_ids": prompt_ids, "image_tokens": int(embeddings.shape[0]),
    "embeddings": [round(v, 7) for v in embeddings.reshape(-1).tolist()],
    "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()], "greedy": generated,
}
with open(os.path.join(model_dir, "reference_image.json"), "w") as f:
    json.dump(result, f)
print("tokens", result["image_tokens"], "top", list(zip(result["top_ids"], result["top_logits"]))[:5])
print("greedy", generated)
