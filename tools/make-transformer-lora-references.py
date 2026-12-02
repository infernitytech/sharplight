#!/usr/bin/env python3
"""Writes diffusers reference images of a real LoRA on an SD3 / SD3.5, Z-Image or FLUX.2 Klein diffusers folder for RealLoraTests.

The pipeline is loaded with from_pretrained in f32 on --device, the LoRA with load_lora_weights at --scale (diffusers converts kohya /
ComfyUI / ai-toolkit names itself), sampled with the folder's flow-matching Euler scheduler from seeded latents (seed 42). Writes
OUT/reference/{noise,image,image_base}.f32 and index.json: the base (BASE relative to ~/models: a diffusers folder or a transformer-only
file), the LoRA's file name in OUT, and --auxiliary ROLE=PATH companions (relative to ~/models) the test passes when it loads BASE.

Noise shapes: SD3 / Z-Image [1, 16, size/8, size/8], FLUX.2 [1, 128, size/16, size/16] (the pipelines' latent layouts).

Usage: make-transformer-lora-references.py OUT FOLDER BASE LORA --family sd3|zimage|flux2 [--scale 1] [--steps N] [--guidance G]
       [--size 1024] [--auxiliary ROLE=PATH ...] [--device cpu|cuda] [--offload] [--threads 48]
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


SD3_X = {"attn_qkv": ["attn.to_q", "attn.to_k", "attn.to_v"], "attn_proj": ["attn.to_out.0"], "mlp_fc1": ["ff.net.0.proj"], "mlp_fc2": ["ff.net.2"],
          "adaLN_modulation_1": ["norm1.linear"], "attn2_qkv": ["attn2.to_q", "attn2.to_k", "attn2.to_v"], "attn2_proj": ["attn2.to_out.0"]}
SD3_CONTEXT = {"attn_qkv": ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"], "attn_proj": ["attn.to_add_out"],
               "mlp_fc1": ["ff_context.net.0.proj"], "mlp_fc2": ["ff_context.net.2"], "adaLN_modulation_1": ["norm1_context.linear"]}


def convert_sd3_kohya(path, out, blocks):
    """Writes a kohya / sd-scripts SD3 LoRA (Stability's MMDiT names, lora_unet_joint_blocks_{i}_{x,context}_block_*) in diffusers' PEFT names,
    which diffusers' SD3 loader does not convert itself: fused qkv split into q / k / v (the down matrix shared), alpha / rank folded into the up
    matrix, and the last context block's adaLN rows swapped into diffusers' (scale, shift) order."""
    import re

    from safetensors.torch import load_file, save_file

    state = load_file(path)
    converted = {}
    for key in [k for k in state if k.endswith(".lora_down.weight")]:
        module = key.removesuffix(".lora_down.weight")
        match = re.fullmatch(r"lora_unet_joint_blocks_(\d+)_(x|context)_block_(\w+)", module)
        if match is None:
            raise ValueError(f"unknown kohya SD3 module {module}")
        block, stream, name = int(match.group(1)), match.group(2), match.group(3)
        targets = (SD3_X if stream == "x" else SD3_CONTEXT)[name]
        down = state[key].float()
        up = state[module + ".lora_up.weight"].float()
        alpha = state.get(module + ".alpha")
        up = up * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        if stream == "context" and name == "adaLN_modulation_1" and block == blocks - 1:
            up = torch.cat(up.chunk(2, dim=0)[::-1], dim=0)
        for target, part in zip(targets, up.chunk(len(targets), dim=0)):
            converted[f"transformer.transformer_blocks.{block}.{target}.lora_A.weight"] = down.clone()
            converted[f"transformer.transformer_blocks.{block}.{target}.lora_B.weight"] = part.contiguous()
    save_file(converted, out)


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
    parser.add_argument("--convert-sd3-kohya", action="store_true", help="convert the kohya SD3 file to diffusers names first (see convert_sd3_kohya)")
    parser.add_argument("--no-metadata", action="store_true",
                        help="load the bare tensors, without the file's PEFT lora_adapter_metadata (lora_alpha, use_rslora), as ComfyUI and Sharplight do")
    parser.add_argument("--rename", nargs="*", default=[],
                        help="OLD=NEW prefixes renamed before diffusers loads the file (ai-toolkit's lora_te1.=text_encoder., which diffusers ignores)")
    parser.add_argument("--offload", action="store_true", help="CUDA with diffusers' model CPU offload (f32 components one at a time)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    # Plain f32 products on CUDA (no TF32 in matmuls or convolutions).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from diffusers import DiffusionPipeline

    steps = args.steps or DEFAULTS[args.family][0]
    guidance = args.guidance if args.guidance is not None else DEFAULTS[args.family][1]
    prompt = args.prompt or PROMPTS[args.family]
    pipe = DiffusionPipeline.from_pretrained(args.folder, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=False)
    if args.offload:
        pipe.enable_model_cpu_offload(device=args.device)
    else:
        pipe.to(args.device)
    if args.family == "flux2":
        noise = torch.randn(1, pipe.transformer.config.in_channels, args.size // 16, args.size // 16, generator=torch.Generator().manual_seed(42))
    else:
        noise = torch.randn(1, 16, args.size // 8, args.size // 8, generator=torch.Generator().manual_seed(42))
    folder = os.path.join(args.out, "reference")
    index = {}
    save(folder, "noise", noise, index)
    kwargs = dict(height=args.size, width=args.size, num_inference_steps=steps, guidance_scale=guidance, output_type="pt")
    save(folder, "image_base", pipe(prompt=prompt, latents=noise.clone().to(args.device), **kwargs).images[0], index)
    lora = os.path.abspath(args.lora)
    if args.convert_sd3_kohya:
        import tempfile
        lora = os.path.join(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")), "converted.safetensors")
        convert_sd3_kohya(args.lora, lora, pipe.transformer.config.num_layers)
    if args.no_metadata or args.rename:
        from safetensors.torch import load_file
        state = load_file(lora)
        for old, new in (item.split("=", 1) for item in args.rename):
            state = {new + k[len(old):] if k.startswith(old) else k: v for k, v in state.items()}
        # diffusers reads text encoder modules only in its own format (lora_linear_layer.down / up), not PEFT's lora_A / lora_B.
        state = {k.replace(".lora_A.weight", ".lora_linear_layer.down.weight").replace(".lora_B.weight", ".lora_linear_layer.up.weight")
                 if k.startswith("text_encoder") else k: v for k, v in state.items()}
        pipe.load_lora_weights(state, adapter_name="lora")
    else:
        pipe.load_lora_weights(os.path.dirname(lora), weight_name=os.path.basename(lora), adapter_name="lora")
    if not pipe.get_list_adapters():
        raise SystemExit("diffusers loaded no module of the LoRA")
    pipe.set_adapters(["lora"], adapter_weights=[args.scale])
    save(folder, "image", pipe(prompt=prompt, latents=noise.clone().to(args.device), **kwargs).images[0], index)
    auxiliary = dict(item.split("=", 1) for item in args.auxiliary)
    with open(os.path.join(folder, "index.json"), "w") as f:
        json.dump({"tensors": index, "base": args.base, "lora": os.path.basename(args.lora), "family": args.family, "scale": args.scale,
                   "steps": steps, "guidance": guidance, "size": args.size, "prompt": prompt, "auxiliary": auxiliary,
                   "metadata": not args.no_metadata}, f, indent=1)
    print("written", args.out)


if __name__ == "__main__":
    main()
