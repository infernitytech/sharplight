"""Greedy reference of the tiny Hunyuan v4 Flash VL checkpoint from the transformers port (issue #477).

Usage: python hy_v4_flash_vl_hf_reference.py <tiny-random-hy-v4-flash-vl dir> <scratch dir> <sliding window> [--hash-image-ids]
       [--index-topk N] [--suffix TEXT]

Needs transformers with hy_v4_flash (huggingface/transformers pull request 50903, run at eb1d5db4; not in a release as of 2026-11-30). Runs its text
model (CPU, f32, eager, the whole sequence per step) on the prompt of TinyHyV4FlashVisionTests with libmtmd's image embeddings
(reference-<image>.bin) at the M-RoPE positions (p, p + row, p + column), overriding the sliding window of config.json. The port masks the
window by row index (kv_idx > q_idx - window). --hash-image-ids hashes the image placeholder id for image rows in the Engram n-grams, which is
the port's own behaviour (and vLLM's, SGLang's and Sharplight's since #483); without it they enter as the pad id, as in llama.cpp. With window 64
and without the flag the ids equal libmtmd's.
--index-topk overrides the indexer budget (sparse regime, #478: the pooled keys rotate at their first token's M-RoPE positions), --suffix appends
text after the prompt (a long text after the image puts the later rows beyond the budget).
The tiny tower does not load into the port's (other projector width) and is not used.
"""
import json
import os
import shutil
import struct
import sys

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast
from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashForConditionalGeneration

args = sys.argv[1:]
hash_image_ids = "--hash-image-ids" in args
args = [a for a in args if a != "--hash-image-ids"]
index_topk = suffix = None
if "--index-topk" in args:
    at = args.index("--index-topk")
    index_topk = int(args[at + 1])
    del args[at:at + 2]
if "--suffix" in args:
    at = args.index("--suffix")
    suffix = args[at + 1]
    del args[at:at + 2]
src, out, window = args
window = int(window)
PROMPT = "The picture <｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜> shows" + (suffix or "")
PAD = 1   # engram_pad_id

text = json.load(open(os.path.join(src, "config.json")))
vision = text.pop("vision_config")
tokens = {k: text.pop(k) for k in list(text) if k.endswith("_token_id") and k.startswith(("image", "vision"))}
text.update(model_type="hy_v4_flash_text", sliding_window=window, window_size=[window - 1, 0], engram_fp8_embedding=False,
            engram_lookup_table_size=text["vocab_size"], pad_token_id=PAD, bos_token_id=0, eos_token_id=0)
if index_topk is not None:
    text.update(index_topk=index_topk)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(dict(architectures=["HYV4FlashForConditionalGeneration"], model_type="hy_v4_flash", text_config=text, vision_config=vision,
                   dtype="float32", **tokens), f)
shutil.copy(os.path.join(src, "model.safetensors"), out)
model, info = HYV4FlashForConditionalGeneration.from_pretrained(out, dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
                                                                ignore_mismatched_sizes=True)
assert not info["missing_keys"] and not info["unexpected_keys"] and all("vision_tower" in k[0] for k in info["mismatched_keys"]), info
model.eval()
lm = model.model.language_model
prompt = PreTrainedTokenizerFast(tokenizer_file=os.path.join(src, "tokenizer.json"))(PROMPT, add_special_tokens=False).input_ids
image_id = tokens["image_token_id"]

for image, rows, columns in (("sine-128x96", 3, 4), ("cos-150x70", 2, 5)):
    with open(os.path.join(src, f"reference-{image}.bin"), "rb") as f:
        n, width = struct.unpack("ii", f.read(8))
        rows_of_image = torch.tensor(np.frombuffer(f.read(), np.float32).reshape(n, width).copy())
    at = prompt.index(image_id)
    ids = prompt[:at] + [image_id] * n + prompt[at + 1:]
    positions = [(k,) * 3 for k in range(at)] + [(at, at + r, at + c) for r in range(rows) for c in range(columns + 1)]
    following = at + max(columns + 1, rows)
    while len(positions) < len(ids):
        positions.append((following,) * 3)
        following += 1
    greedy, gaps = [], []
    for _ in range(16):
        t = torch.tensor(ids)[None]
        embeddings = lm.embed_tokens(t).clone()
        embeddings[0, at:at + n] = rows_of_image
        is_image = torch.zeros_like(t, dtype=torch.bool)
        is_image[0, at:at + n] = True
        grams = lm.build_ngram_tokens(t if hash_image_ids else t.masked_fill(is_image, PAD), None)
        with torch.no_grad():
            h = lm(inputs_embeds=embeddings, position_ids=torch.tensor(positions).T[:, None], ngram_tokens=grams, engram_mask=~is_image,
                   use_cache=False).last_hidden_state
            value, index = model.lm_head(h[0, -1]).topk(2)
        greedy.append(int(index[0]))
        gaps.append(round(float(value[0] - value[1]), 3))
        ids.append(greedy[-1])
        positions.append((following,) * 3)
        following += 1
    print(f"{image} window {window}{'' if index_topk is None else f' index_topk {index_topk}'} ({len(prompt)} prompt tokens): {greedy}\n  top-2 gaps {gaps}")
