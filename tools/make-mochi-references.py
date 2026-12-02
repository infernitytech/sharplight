#!/usr/bin/env python3
"""Diffusers references of the real Mochi 1 pipeline (genmo/mochi-1-preview diffusers folder) for the video-generation tests.

Runs the diffusers MochiPipeline in f32 on CUDA (TF32 off) with explicit initial latents (components moved to the GPU only while they
run) and writes, to OUT/reference: tokens (prompt / negative ids), text_hidden / negative_hidden (the masked T5 states on 256 tokens)
with text_mask / negative_mask, noise [C, T, h, w], transformer_out (one conditional evaluation on the noise at σ = 0.75, as the
Sharplight graph returns it: the negated Mochi prediction, [C, T, h, w]), video [F, 3, H, W] in [0, 1], index.json.

The f32 transformer is 40 GB and T5-XXL 19 GB: the GPU needs ~45 GB, the host ~70 GB (the T5 is freed before the denoising loop).

Usage: make-mochi-references.py MODEL_FOLDER OUT [--frames 19] [--height 480] [--width 848] [--steps 20]
Requires torch (CUDA), diffusers, transformers, sentencepiece.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

PROMPT = ("Close-up of a chameleon's eye, with its scaly skin changing color. Ultra high resolution 4k.")
NEGATIVE = ""
SIGMA = 0.75


def save(folder, index, name, tensor):
    array = tensor.detach().to(torch.float32).cpu().numpy()
    array.astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(array.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--frames", type=int, default=19)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=4.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from diffusers import MochiPipeline

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = os.path.join(args.out, "reference")
    os.makedirs(folder, exist_ok=True)
    index = {}
    pipe = MochiPipeline.from_pretrained(args.model, torch_dtype=torch.float32)
    pipe.enable_model_cpu_offload()
    tokens = {p: pipe.tokenizer(p, add_special_tokens=True)["input_ids"] for p in (PROMPT, NEGATIVE)}
    embeds, mask, negative, negative_mask = pipe.encode_prompt(PROMPT, NEGATIVE, do_classifier_free_guidance=True, max_sequence_length=256)
    save(folder, index, "text_hidden", embeds[0])
    save(folder, index, "text_mask", mask[0].float())
    save(folder, index, "negative_hidden", negative[0])
    save(folder, index, "negative_mask", negative_mask[0].float())

    z = pipe.transformer.config.in_channels
    latent_frames = (args.frames - 1) // 6 + 1
    lh, lw = args.height // 8, args.width // 8
    generator = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(z, latent_frames, lh, lw, generator=generator)
    save(folder, index, "noise", noise)

    # The Sharplight graph takes σ · 1000 and returns ε − x₀; Mochi takes (1 − σ) · 1000 and predicts x₀ − ε.
    transformer = pipe.transformer.to("cuda")
    out = transformer(noise[None].cuda(), embeds.cuda(), torch.tensor([(1 - SIGMA) * 1000.0]).cuda(), mask.cuda(), return_dict=False)[0]
    save(folder, index, "transformer_out", -out[0])
    transformer.to("cpu")
    del out
    torch.cuda.empty_cache()

    # The pipeline gets the states: frees the f32 T5-XXL (19 GB of host memory) before the denoising loop.
    pipe.text_encoder = None
    torch.cuda.empty_cache()
    start = time.time()
    video = pipe(prompt_embeds=embeds, prompt_attention_mask=mask, negative_prompt_embeds=negative, negative_prompt_attention_mask=negative_mask,
                 height=args.height, width=args.width, num_frames=args.frames, num_inference_steps=args.steps, guidance_scale=args.guidance,
                 latents=noise[None].clone(), output_type="np", max_sequence_length=256).frames[0]
    elapsed = time.time() - start
    save(folder, index, "video", torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2))
    with open(os.path.join(folder, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "negative_prompt": NEGATIVE, "tokens": tokens, "frames": args.frames,
                   "height": args.height, "width": args.width, "steps": args.steps, "guidance_scale": args.guidance, "seed": args.seed,
                   "seconds": elapsed, "transformer_timestep": SIGMA * 1000.0}, f, indent=1)
    print(f"wrote {args.out} ({elapsed:.1f} s for the pipeline)")


if __name__ == "__main__":
    main()
