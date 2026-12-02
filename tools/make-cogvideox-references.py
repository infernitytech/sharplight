#!/usr/bin/env python3
"""Diffusers references of a real CogVideoX pipeline (THUDM/CogVideoX-2b / -5b diffusers folders) for the video-generation tests.

Runs the diffusers CogVideoXPipeline in f32 on CUDA (TF32 off) with explicit initial latents (components moved to the GPU only while they
run) and writes, to OUT/reference: tokens (prompt / negative ids), text_hidden / negative_hidden (the unmasked T5 states on 226 tokens),
noise [C, T, h, w], transformer_out (one conditional evaluation on the noise at timestep 999, [C, T, h, w]), video [F, 3, H, W] in [0, 1],
index.json.

Usage: make-cogvideox-references.py MODEL_FOLDER OUT [--frames 49] [--height 480] [--width 720] [--steps 20]
Requires torch (CUDA), diffusers, transformers, sentencepiece.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

PROMPT = ("A panda, dressed in a small red jacket and a tiny hat, sits on a wooden stool in a serene bamboo forest. "
          "The panda's fluffy paws strum a miniature acoustic guitar, producing soft, melodic tunes.")
NEGATIVE = "blurry, low quality, distorted"


def save(folder, index, name, tensor):
    array = tensor.detach().to(torch.float32).cpu().numpy()
    array.astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(array.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from diffusers import CogVideoXPipeline

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = os.path.join(args.out, "reference")
    os.makedirs(folder, exist_ok=True)
    index = {}
    pipe = CogVideoXPipeline.from_pretrained(args.model, torch_dtype=torch.float32)
    pipe.enable_model_cpu_offload()
    tokens = {p: pipe.tokenizer(p, add_special_tokens=True)["input_ids"] for p in (PROMPT, NEGATIVE)}
    embeds, negative = pipe.encode_prompt(PROMPT, NEGATIVE, do_classifier_free_guidance=True, max_sequence_length=226)
    save(folder, index, "text_hidden", embeds[0])
    save(folder, index, "negative_hidden", negative[0])

    z = pipe.transformer.config.in_channels
    latent_frames = (args.frames - 1) // 4 + 1
    lh, lw = args.height // 8, args.width // 8
    generator = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(z, latent_frames, lh, lw, generator=generator)
    save(folder, index, "noise", noise)

    transformer = pipe.transformer.to("cuda")
    rotary = pipe._prepare_rotary_positional_embeddings(args.height, args.width, latent_frames, torch.device("cuda")) \
        if transformer.config.use_rotary_positional_embeddings else None
    out = transformer(noise.permute(1, 0, 2, 3)[None].cuda(), embeds.cuda(), torch.tensor([999]).cuda(), image_rotary_emb=rotary,
                      return_dict=False)[0]
    save(folder, index, "transformer_out", out[0].permute(1, 0, 2, 3))
    transformer.to("cpu")
    del out
    torch.cuda.empty_cache()

    # The pipeline gets the states: frees the f32 T5-XXL (19 GB of host memory) before the VAE decode.
    pipe.text_encoder = None
    torch.cuda.empty_cache()
    start = time.time()
    video = pipe(prompt_embeds=embeds, negative_prompt_embeds=negative, height=args.height, width=args.width, num_frames=args.frames,
                 num_inference_steps=args.steps, guidance_scale=args.guidance, latents=noise.permute(1, 0, 2, 3)[None].clone(),
                 output_type="np", max_sequence_length=226).frames[0]
    elapsed = time.time() - start
    save(folder, index, "video", torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2))
    with open(os.path.join(folder, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "negative_prompt": NEGATIVE, "tokens": tokens, "frames": args.frames,
                   "height": args.height, "width": args.width, "steps": args.steps, "guidance_scale": args.guidance, "seed": args.seed,
                   "seconds": elapsed, "transformer_timestep": 999.0}, f, indent=1)
    print(f"wrote {args.out} ({elapsed:.1f} s for the pipeline)")


if __name__ == "__main__":
    main()
