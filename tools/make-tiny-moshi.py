"""A tiny random Moshi in the moshi package's release layout, for the .slm round trip and the tiny parity cases of MoshiTests.

The LM has Moshi's streams, vocabularies, delays and depformer layout (one weight set per step, no positional embedding) at small widths
(temporal transformer 2 x 256, depformer 2 x 128); the Mimi codec and the text tokenizer are copied from a real Moshi folder. The
hyper-parameters go to lm_kwargs.json, which make_moshi_reference.py (Sharplight.TextToSpeech.Tests/tools) applies over the package's defaults.

Usage (68a2a82ba96a; see make_moshi_reference.py for the environment):
  NO_TORCH_COMPILE=1 PYTHONPATH=~/venvs/moshi-pkgs ~/venvs/diffusers-cuda/bin/python tools/make-tiny-moshi.py \
      ~/models/s2s/moshiko-pytorch-bf16 ~/models/s2s/tiny-moshi
"""

import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

TINY = {
    "dim": 256,
    "num_heads": 2,
    "num_layers": 2,
    "depformer_dim": 128,
    "depformer_dim_feedforward": int(4.125 * 128),
    "depformer_num_heads": 2,
    "depformer_num_layers": 2,
}


def release_layout(state):
    """The released checkpoints' names: the per-step attention projections fused (in_projs.{i}.weight -> in_proj_weight, out_projs.{i}.weight -> out_proj.weight)."""
    out = {}
    fused = {}
    for k, v in state.items():
        for split, name in ((".in_projs.", ".in_proj_weight"), (".out_projs.", ".out_proj.weight")):
            if split in k:
                stem, rest = k.split(split)
                fused.setdefault(stem + name, []).append((int(rest.split(".")[0]), v))
                break
        else:
            out[k] = v
    for k, parts in fused.items():
        out[k] = torch.cat([v for _, v in sorted(parts, key=lambda p: p[0])], dim=0)
    return out


def main():
    source, out = sys.argv[1], sys.argv[2]
    from moshi.models import loaders
    from moshi.models.lm import LMModel

    os.makedirs(out, exist_ok=True)
    torch.manual_seed(1234)
    kwargs = dict(loaders._lm_kwargs) | TINY
    lm = LMModel(device="cpu", dtype=torch.float32, **kwargs)
    with torch.no_grad():
        # The package leaves the attention projections and the depformer at PyTorch's defaults; give every tensor a visible scale.
        for name, p in lm.named_parameters():
            if name.endswith("alpha"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif p.dim() >= 2:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    state = release_layout(lm.state_dict())
    state = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
    save_file(state, os.path.join(out, loaders.MOSHI_NAME))
    for name in (loaders.MIMI_NAME, loaders.TEXT_TOKENIZER_NAME):
        shutil.copyfile(os.path.join(source, name), os.path.join(out, name))
    with open(os.path.join(out, "lm_kwargs.json"), "w") as f:
        json.dump(TINY, f, indent=1)
    print("wrote", out, sum(v.numel() for v in state.values()), "parameters")


if __name__ == "__main__":
    main()
