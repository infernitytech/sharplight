#!/usr/bin/env python3
"""#2351: a vLLM-loadable view of a Qwen4-35B-A3B checkpoint whose config says `qwen4_moe`.

vLLM 0.33 registers the model only under its pre-release name `qwen4_exp` (Qwen4ExpForConditionalGeneration; the community
AWQ checkpoint still carries that name and loads as is). The official FP8 and RadixArk's NVFP4 releases say `qwen4_moe`, and
vLLM's config parser rejects them. This makes <dir>-vllmcompat beside <dir>: config.json with the old names (architecture,
model_type, text_config / vision_config model_type), the tokenizer files from <dir>/tokenizer-compat (the standard tokenizer.json
fetch.py keeps, instead of the remote-code tiktoken one), every other file a symlink into <dir>. Weights are not copied.

usage: python3 bench/s1292/vllm_compat.py <checkpoint dir>...     prints the compat dir of each
"""
import json
import os
import sys

RENAMES = {"qwen4_moe": "qwen4_exp", "qwen4_moe_text": "qwen4_exp_text", "qwen4_moe_vision": "qwen4_exp"}


def make(src):
    src = os.path.abspath(src.rstrip("/"))
    dst = src + "-vllmcompat"
    os.makedirs(dst, exist_ok=True)
    tok = os.path.join(src, "tokenizer-compat")
    tok_files = set(os.listdir(tok)) if os.path.isdir(tok) else set()
    for name in sorted(set(os.listdir(src)) | tok_files):
        if name == "config.json":
            continue
        target = os.path.join(tok, name) if name in tok_files else os.path.join(src, name)
        link = os.path.join(dst, name)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.relpath(target, dst), link)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["architectures"] = [a.replace("Qwen4Moe", "Qwen4Exp") for a in cfg.get("architectures", [])]
    for c in (cfg, cfg.get("text_config", {}), cfg.get("vision_config", {})):
        if c.get("model_type") in RENAMES:
            c["model_type"] = RENAMES[c["model_type"]]
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return dst


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        print(make(d))
