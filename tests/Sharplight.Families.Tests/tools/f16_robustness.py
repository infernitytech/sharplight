"""How sensitive a tiny random checkpoint is to the f16 rounding of GPU tensor-core GEMMs, measured in transformers alone.

Usage: python f16_robustness.py <model_dir> <new_tokens>     (prompt ids from <model_dir>/reference_logits.json, hf_greedy_reference.py --logits)

Runs the checkpoint twice in float32, once as is and once with every nn.Linear's weight and input rounded to f16 (what the GEMMs on NVIDIA
Vulkan / CUDA read), and prints one JSON line: the largest prompt-logit change relative to the largest logit ("rel"; FamilyGenerationTests
allows 2e-2 on GPUs), the number of greedy ids both runs agree on and the smallest fp32 margin among them. A checkpoint whose router or
indexer top-k has near-ties shows a large "rel" here even though the engine is right: pick another seed / weight std in the generator
(mk_tiny_remote_code.py TINY_SEED / TINY_WEIGHT_STD) before bisecting GPU kernels. This rounding is harsher than the engine's (norm outputs,
routers and f32 accumulation stay exact there), so passing here is a sufficient margin, not a reproduction.
"""
import json
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM

import remote_code_compat  # noqa: F401  (transformers 4.x remote code on transformers 5)

path, n = sys.argv[1], int(sys.argv[2])
ids = torch.tensor([json.load(open(f"{path}/reference_logits.json"))["prompt_ids"]])
remote = not hasattr(transformers, (json.load(open(f"{path}/config.json")).get("architectures") or [""])[0])


def load(f16):
    m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=remote, dtype=torch.float32).eval()
    if f16:
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                with torch.no_grad():
                    mod.weight.copy_(mod.weight.half().float())
                mod.register_forward_pre_hook(lambda _, a: (a[0].half().float(),) + a[1:])
    return m


def greedy(m):
    x, out, margins, first = ids, [], [], None
    with torch.no_grad():
        for _ in range(n):
            logits = m(x).logits[0, -1]
            first = logits.clone() if first is None else first
            top = logits.topk(2)
            margins.append((top.values[0] - top.values[1]).item())
            out.append(top.indices[0].item())
            x = torch.cat([x, top.indices[:1].view(1, 1)], 1)
    return first, out, margins


a, ids_a, margins = greedy(load(False))
b, ids_b, _ = greedy(load(True))
agree = next((i for i in range(n) if ids_a[i] != ids_b[i]), n)
print(json.dumps(dict(rel=(a - b).abs().max().item() / a.abs().max().item(), absdiff=(a - b).abs().max().item(), agree=agree,
                      min_margin=min(margins[:agree]) if agree else None, ids=ids_a)))
