"""Merges a colpali-engine ColQwen2 / ColQwen2.5 LoRA release into a transformers `colqwen2` checkpoint (ColQwen2ForRetrieval layout).

    python merge_colqwen_adapter.py BASE_DIR ADAPTER_DIR OUT_DIR [COMPARE_DIR]

BASE_DIR is the colpali-engine base (e.g. vidore/colqwen2.5-base: `model.*`, `visual.*`, `custom_text_proj.*`), ADAPTER_DIR the PEFT release
(e.g. vidore/colqwen2.5-v0.2: adapter_config.json, adapter_model.safetensors, tokenizer files). Every LoRA pair is merged as
W + (alpha / r) * B @ A in float32 and stored in the base's dtype (bfloat16), as PEFT's merge_and_unload does on a bfloat16 model. The names become
transformers 5's (`vlm.model.language_model.*`, `vlm.model.visual.*`, `embedding_proj_layer.*`); config.json is a `colqwen2` config with the base's
`qwen2_5_vl` (or `qwen2_vl`) config as `vlm_config`; the tokenizer and preprocessor files come from the adapter release.

With COMPARE_DIR (another transformers-format merge, e.g. Sahil-Kabir/colqwen2.5-v0.2-hf), prints the largest difference per tensor class.
Needs torch, safetensors and transformers (for the config) only; no peft, no colpali-engine.
"""
import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE, ADAPTER, OUT = sys.argv[1:4]
COMPARE = sys.argv[4] if len(sys.argv) > 4 else None


def tensors(directory):
    index = os.path.join(directory, "model.safetensors.index.json")
    files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
    out = {}
    for f in files:
        with safe_open(os.path.join(directory, f), "pt") as h:
            for k in h.keys():
                out[k] = h.get_tensor(k)
    return out


def hf_name(name):
    if name.startswith("custom_text_proj."):
        return "embedding_proj_layer." + name[len("custom_text_proj."):]
    if name.startswith("visual."):
        return "vlm.model." + name
    if name.startswith("model.language_model.") or name.startswith("model.visual."):
        return "vlm." + name
    if name.startswith("model."):
        return "vlm.model.language_model." + name[len("model."):]
    if name.startswith("lm_head."):
        return "vlm." + name
    raise ValueError(name)


cfg = json.load(open(os.path.join(ADAPTER, "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]
assert not cfg.get("use_dora") and not cfg.get("use_rslora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern"), "plain LoRA only"
with safe_open(os.path.join(ADAPTER, "adapter_model.safetensors"), "pt") as h:
    lora = {k: h.get_tensor(k) for k in h.keys()}

base = tensors(BASE)
merged, used = {}, set()
for name, w in base.items():
    stem = name[: -len(".weight")] if name.endswith(".weight") else None
    a_name, b_name = f"base_model.model.{stem}.lora_A.weight", f"base_model.model.{stem}.lora_B.weight"
    if stem is not None and a_name in lora:
        a, b = lora[a_name].float(), lora[b_name].float()
        w = (w.float() + scale * (b @ a)).to(w.dtype)
        used.update((a_name, b_name))
    merged[hf_name(name)] = w.contiguous()
unused = sorted(set(lora) - used)
assert not unused, f"adapter tensors without a base weight: {unused[:5]}"
print(f"merged {len(used) // 2} LoRA pairs (scale {scale}) into {len(merged)} tensors")

if "vlm.lm_head.weight" in merged:
    del merged["vlm.lm_head.weight"]   # ColQwen2ForRetrieval has no head (tied embeddings)

os.makedirs(OUT, exist_ok=True)
shards, current, size = [], {}, 0
for k in sorted(merged):
    n = merged[k].numel() * merged[k].element_size()
    if current and size + n > 4_500_000_000:
        shards.append(current)
        current, size = {}, 0
    current[k] = merged[k]
    size += n
shards.append(current)
weight_map = {}
for i, shard in enumerate(shards):
    fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
    save_file(shard, os.path.join(OUT, fname), metadata={"format": "pt"})
    weight_map.update({k: fname for k in shard})
json.dump({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in merged.values())}, "weight_map": weight_map},
          open(os.path.join(OUT, "model.safetensors.index.json"), "w"), indent=2)

# The base's config.json leaves the vision tower's defaults out (vidore/colqwen2.5-base has no depth, heads, ...): transformers' resolved
# vision_config replaces it; the rest stays as written.
from transformers import AutoConfig
vlm = json.load(open(os.path.join(BASE, "config.json")))
vlm["vision_config"] = AutoConfig.from_pretrained(BASE).to_dict()["vision_config"]
for k in ("architectures", "auto_map", "_name_or_path", "torch_dtype"):
    vlm.pop(k, None)
dim = merged["embedding_proj_layer.weight"].shape[0]
json.dump({"architectures": ["ColQwen2ForRetrieval"], "model_type": "colqwen2", "embedding_dim": dim, "initializer_range": 0.02,
           "dtype": "bfloat16", "vlm_config": vlm}, open(os.path.join(OUT, "config.json"), "w"), indent=2)
for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json", "chat_template.jinja",
          "preprocessor_config.json", "video_preprocessor_config.json"):
    if os.path.exists(os.path.join(ADAPTER, f)):
        shutil.copy(os.path.join(ADAPTER, f), os.path.join(OUT, f))
for f in ("tokenizer_config.json", "preprocessor_config.json"):
    p = os.path.join(OUT, f)
    if os.path.exists(p):
        c = json.load(open(p))
        c["processor_class"] = "ColQwen2Processor"
        json.dump(c, open(p, "w"), indent=2)
print("wrote", OUT)

if COMPARE:
    other = tensors(COMPARE)
    missing = sorted(set(merged) ^ set(other))
    print("names only in one:", missing[:10])
    worst = {}
    for k in sorted(set(merged) & set(other)):
        d = (merged[k].float() - other[k].float()).abs().max().item()
        cls = re.sub(r"\.\d+\.", ".N.", k)
        worst[cls] = max(worst.get(cls, 0.0), d)
    for cls, d in sorted(worst.items(), key=lambda x: -x[1])[:12]:
        print(f"  {d:.3g}  {cls}")
    print("max difference", max(worst.values()))
