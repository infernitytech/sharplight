#!/usr/bin/env python3
"""Writes the reference drafts of Raon-1 nano's MTP block for the speculative-decoding tests: <model>/raon1_nano_mtp_reference.json, a list of
{prompt, pending, drafts}.

The head is KRAFTON's own Raon1NanoMTP (modeling_raon1_nano.py, loaded from mtp/model.safetensors with load_mtp): row i pairs the target's final
normed hidden state at i with the embedding of the token after i, the block runs causally over the rows, and the tied lm_head of the target gives
the draft logits. The last prompt row (token = the target's greedy next token, "pending") gives the first draft; every further draft appends a row
that reads the previous draft and the head's own (normed) output of the previous row, as KRAFTON's llama.cpp fork chains it. Three drafts per
prompt; the minimum top-2 logit gap is printed.

Raon1NanoMTP accepts only the 24-layer release; for the tiny checkpoint the check is satisfied while it is built.

Usage: raon1_nano_mtp_reference.py [MODEL_DIR] [PROMPTS_JSON]   (default ~/models/hf/tiny-random-raon1-nano and three fixed id lists;
PROMPTS_JSON: a file with a list of prompt id lists, e.g. chat prompts for the real model)
Needs torch, transformers >= 5.16 and safetensors.
"""
import importlib
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/hf/tiny-random-raon1-nano")
DRAFTS = 3
PROMPTS = [[11, 22, 33, 44, 55, 66, 77, 88, 99], [1001, 2002, 3003, 4004, 5005], [7, 8, 9, 7, 8, 9, 7, 8, 9, 7, 8]]
if len(sys.argv) > 2:
    with open(sys.argv[2]) as f:
        PROMPTS = json.load(f)

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, trust_remote_code=True).eval()
modeling = importlib.import_module(type(model).__module__)
layers = model.config.num_hidden_layers
model.config.num_hidden_layers = 24   # Raon1NanoMTP's release check
try:
    mtp = modeling.Raon1NanoMTP.from_file(model, os.path.join(MODEL, "mtp", "model.safetensors")) if layers == 24 else None
    if mtp is None:
        # from_file insists on the prefix model.layers.24.; read the tiny block's own prefix instead.
        from safetensors.torch import load_file

        mtp = modeling.Raon1NanoMTP(model)
        prefix = f"model.layers.{layers}."
        state = {}
        for name, tensor in load_file(os.path.join(MODEL, "mtp", "model.safetensors")).items():
            name = name[len(prefix):]
            state[name if name.startswith(("enorm.", "hnorm.", "eh_proj.", "shared_head.")) else "block." + name] = tensor
        mtp.load_state_dict(state, strict=True)
finally:
    model.config.num_hidden_layers = layers
mtp = mtp.float().eval()
embed = model.get_input_embeddings()

cases, gaps = [], []
with torch.no_grad():
    for prompt in PROMPTS:
        out = model(input_ids=torch.tensor([prompt]), output_hidden_states=True, use_cache=False)
        pending = int(out.logits[0, -1].argmax())
        hidden = out.hidden_states[-1][0]                      # final normed states [T, H]
        tokens = prompt[1:] + [pending]
        drafts = []
        for _ in range(DRAFTS):
            states = mtp(embed(torch.tensor([tokens])), hidden.unsqueeze(0))[0]
            logits = model.lm_head(states[-1])
            top = torch.topk(logits, 2)
            gaps.append(float(top.values[0] - top.values[1]))
            draft = int(top.indices[0])
            drafts.append(draft)
            hidden = torch.cat([hidden, states[-1:]], dim=0)   # the next row reads the head's own output
            tokens = tokens + [draft]
        cases.append({"prompt": prompt, "pending": pending, "drafts": drafts})

path = os.path.join(MODEL, "raon1_nano_mtp_reference.json")
with open(path, "w") as f:
    json.dump(cases, f, indent=1)
print(json.dumps(cases))
print("min top-2 gap %.4f" % min(gaps))
print("wrote", path)
