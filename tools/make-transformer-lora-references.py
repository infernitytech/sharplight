#!/usr/bin/env python3
"""Writes diffusers reference images of a real LoRA on an SD3 / SD3.5, Z-Image or FLUX.2 Klein diffusers folder for RealLoraTests.

The pipeline is loaded with from_pretrained in f32 on --device, the LoRA with load_lora_weights at --scale (diffusers converts kohya /
ComfyUI / ai-toolkit names itself), sampled with the folder's flow-matching Euler scheduler from seeded latents (seed 42). Writes
OUT/reference/{noise,image,image_base}.f32 and index.json: the base (BASE relative to ~/models: a diffusers folder or a transformer-only
file), the LoRA's file name in OUT, and --auxiliary ROLE=PATH companions (relative to ~/models) the test passes when it loads BASE.

Noise shapes: SD3 / Z-Image [1, 16, size/8, size/8], FLUX.2 [1, 128, size/16, size/16] (the pipelines' latent layouts).

Usage: make-transformer-lora-references.py OUT FOLDER BASE LORA --family sd3|zimage|flux2 [--scale 1] [--steps N] [--guidance G]
       [--size 1024] [--auxiliary ROLE=PATH ...] [--device cpu] [--threads 48]
"""

import argparse
import json
import os

import torch

PROMPTS = {
    "sd3": "a portrait photograph of a young woman with short hair in a park, autumn leaves, detailed",
    "zimage": "a cozy cabin in a snowy forest at night, warm light in the windows, a deer in front",
    "flux2": "a red fox sitting on a mossy rock in a forest, morning light",
}
DEFAULTS = {"sd3": (28, 4.5), "zimage": (9, 0.0), "flux2": (4, 1.0)}


def save(folder, name, tensor, index):
    os.makedirs(folder, exist_ok=True)
    tensor.detach().to(torch.float32).cpu().numpy().astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(tensor.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("folder")
    parser.add_argument("base")
    parser.add_argument("lora")
    parser.add_argument("--family", required=True, choices=sorted(PROMPTS))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--auxiliary", nargs="*", default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    from diffusers import DiffusionPipeline

    steps = args.steps or DEFAULTS[args.family][0]
    guidance = args.guidance if args.guidance is not None else DEFAULTS[args.family][1]
    prompt = args.prompt or PROMPTS[args.family]
    pipe = DiffusionPipeline.from_pretrained(args.folder, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=False)
    pipe.to(args.device)
    if args.family == "flux2":
        noise = torch.randn(1, pipe.transformer.config.in_channels, args.size // 16, args.size // 16, generator=torch.Generator().manual_seed(42))
    else:
        noise = torch.randn(1, 16, args.size // 8, args.size // 8, generator=torch.Generator().manual_seed(42))
    folder = os.path.join(args.out, "reference")
    index = {}
    save(folder, "noise", noise, index)
    kwargs = dict(height=args.size, width=args.size, num_inference_steps=steps, guidance_scale=guidance, output_type="pt")
    save(folder, "image_base", pipe(prompt, latents=noise.clone().to(args.device), **kwargs).images[0], index)
    pipe.load_lora_weights(os.path.dirname(os.path.abspath(args.lora)), weight_name=os.path.basename(args.lora), adapter_name="lora")
    pipe.set_adapters(["lora"], adapter_weights=[args.scale])
    save(folder, "image", pipe(prompt, latents=noise.clone().to(args.device), **kwargs).images[0], index)
    auxiliary = dict(item.split("=", 1) for item in args.auxiliary)
    with open(os.path.join(folder, "index.json"), "w") as f:
        json.dump({"tensors": index, "base": args.base, "lora": os.path.basename(args.lora), "family": args.family, "scale": args.scale,
                   "steps": steps, "guidance": guidance, "size": args.size, "prompt": prompt, "auxiliary": auxiliary}, f, indent=1)
    print("written", args.out)


if __name__ == "__main__":
    main()
