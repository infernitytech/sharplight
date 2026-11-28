"""Greedy reference ids of a Raon-1 mini checkpoint with reasoning-effort steering at several efforts (KRAFTON's remote code, fp32).

Usage: python raon1_effort_reference.py <model_dir> <new_tokens> <prompt> [effort ...]

For every effort (default: none low medium high xhigh max, plus "default" = set_reasoning_effort(None)) the remote code's
set_reasoning_effort(effort) picks the steering factor (none = thinking off: the config's "none" alpha when above 0, else
NO_THINKING_ALPHA 0.1) and greedy decoding runs from the plain prompt (no chat template). Writes
<model_dir>/reference_efforts.json ({"prompt", "prompt_ids", "efforts": {effort: {"ids", "margins", "alpha"}}}) and prints each
effort's ids and smallest top-2 margin. Raon1EffortTests compares the engine with it (tiny checkpoint: TINY_SEED=1 TINY_STEERING=1
mk_tiny_raon1.py).
"""
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remote_code_compat  # noqa: F401,E402  (transformers 4.x remote code on transformers 5)

model_dir, new_tokens, prompt = sys.argv[1], int(sys.argv[2]), sys.argv[3]
efforts = sys.argv[4:] or ["default", "none", "low", "medium", "high", "xhigh", "max"]
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir)
prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
result = {"prompt": prompt, "prompt_ids": prompt_ids[0].tolist(), "efforts": {}}
for effort in efforts:
    model.set_reasoning_effort(None if effort == "default" else effort)
    alpha = next(layer.effort_alpha for layer in model.model.layers if hasattr(getattr(layer, "moe", None), "reasoning_effort_steering"))
    ids, generated, margins = prompt_ids, [], []
    with torch.no_grad():
        for _ in range(new_tokens):
            logits = model(input_ids=ids).logits[0, -1]
            top = torch.topk(logits, 2)
            margins.append(float(top.values[0] - top.values[1]))
            generated.append(int(top.indices[0]))
            ids = torch.cat([ids, top.indices[:1].view(1, 1)], dim=1)
    result["efforts"][effort] = {"ids": generated, "margins": margins, "alpha": alpha}
    print(f"{effort} (alpha {alpha}): min margin {min(margins):.4f}")
    print("  ids:", ",".join(str(i) for i in generated))

with open(os.path.join(model_dir, "reference_efforts.json"), "w") as f:
    json.dump(result, f)
