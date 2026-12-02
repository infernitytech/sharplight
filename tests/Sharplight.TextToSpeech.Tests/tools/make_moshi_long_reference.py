"""Long-conversation reference of the tiny Moshi for MoshiTests (#872): the moshi package's LMGen past its 3000-frame attention context.

Runs `LMGen` greedily (use_sampling=False, CPU, float32) for --steps frames on tools/make-tiny-moshi.py's tiny model, with the user's codes cycling
through the 40 frames of the tiny reference's codes.i32 (no Mimi run needed). The temporal transformer's RingKVCache keeps the last `context`
(3000) positions: keys with 0 <= pos_q - pos_k < context. Per step it records the generated text token, the 8 generated codes, the temporal
transformer's output (after out_norm) and the top-2 margins of the text and depformer logits.

Usage (fedora-blackwell: torch from ~/venvs/diffusers, the moshi package in ~/venvs/moshi-pkgs as for make_moshi_reference.py):
  NO_TORCH_COMPILE=1 PYTHONPATH=~/venvs/moshi-pkgs ~/venvs/diffusers/bin/python make_moshi_long_reference.py \
      ~/models/s2s/tiny-moshi ~/models/s2s/tiny-moshi-ref ~/models/s2s/tiny-moshi-long-ref [--steps 9600]

Writes raw little-endian arrays plus meta.json into the output folder.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch


def margin(logits):
    top = torch.topk(logits.float(), 2)
    return float(top.values[0] - top.values[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("codes", help="folder with codes.i32 [8, frames] and meta.json (make_moshi_reference.py's output)")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=9600)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    from moshi.models import loaders
    from moshi.models.lm import LMGen

    with open(os.path.join(args.codes, "meta.json")) as f:
        frames = json.load(f)["frames"]
    codes = torch.from_numpy(np.fromfile(os.path.join(args.codes, "codes.i32"), "<i4").reshape(8, frames).astype(np.int64))[None]
    with open(os.path.join(args.model, "lm_kwargs.json")) as f:
        overrides = json.load(f)
    lm = loaders.get_moshi_lm(os.path.join(args.model, loaders.MOSHI_NAME), lm_kwargs=dict(loaders._lm_kwargs) | overrides,
                              device="cpu", dtype=torch.float32)
    lm.eval()
    hiddens, text_margins, dep_margins, text_tokens, audio_tokens = [], [], [], [], []
    forward_text = lm.forward_text

    def record_text(sequence, *rest, **kw):
        out, logits = forward_text(sequence, *rest, **kw)
        hiddens.append(out[0, 0].float().clone())
        text_margins.append(margin(logits[0, 0, 0]))
        text_tokens.append(int(logits[0, 0, 0].argmax()))
        return out, logits

    forward_depformer = lm.forward_depformer

    def record_depformer(index, sequence, transformer_out):
        logits = forward_depformer(index, sequence, transformer_out)
        dep_margins.append(margin(logits[0, 0, 0]))
        audio_tokens.append(int(logits[0, 0, 0].argmax()))
        return logits

    lm.forward_text = record_text
    lm.forward_depformer = record_depformer
    gen = LMGen(lm, use_sampling=False, temp=0.8, temp_text=0.7, top_k=250, top_k_text=25)
    context = lm.transformer.layers[0].self_attn.context
    with torch.no_grad(), gen.streaming(1):
        for i in range(args.steps):
            f = i % frames
            gen.step(codes[:, :, f:f + 1])
            if i % 500 == 0:
                print(f"step {i}", file=sys.stderr, flush=True)

    os.makedirs(args.out, exist_ok=True)
    steps = len(hiddens)
    torch.stack(hiddens).numpy().astype("<f4").tofile(os.path.join(args.out, "lm_hidden.f32"))  # [steps, dim]
    np.array(text_tokens, "<i4").tofile(os.path.join(args.out, "lm_text_tokens.i32"))  # [steps]
    np.array(audio_tokens, "<i4").reshape(steps, 8).tofile(os.path.join(args.out, "lm_audio_tokens.i32"))  # [steps, 8]
    np.array(text_margins, "<f4").tofile(os.path.join(args.out, "lm_text_margins.f32"))  # [steps]
    np.array(dep_margins, "<f4").reshape(steps, 8).tofile(os.path.join(args.out, "lm_depth_margins.f32"))  # [steps, 8]
    meta = {"steps": steps, "code_frames": frames, "context": context, "hidden": int(hiddens[0].numel())}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), file=sys.stderr)


if __name__ == "__main__":
    main()
