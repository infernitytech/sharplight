#!/usr/bin/env python3
"""Writes diffusers FluxControlNetPipeline references of a real FLUX.1 ControlNet (e.g. InstantX/FLUX.1-dev-Controlnet-Canny) on FLUX.1-dev.

Union ControlNets (InstantX/FLUX.1-dev-Controlnet-Union, `num_mode`) take --mode (the model card's numbering, canny 0); XLabs ControlNets in
diffusers' layout (XLabs-AI/flux-controlnet-canny-diffusers, `input_hint_block`) get the control pixels instead of VAE latents and the
transformer repeats their residuals (`controlnet_blocks_repeat`), as the pipeline does (#785).

The transformer is a transformer-only GGUF (city96's flux1-dev-Q8_0.gguf, dequantized by diffusers), the text encoders are replaced by
the companion files Sharplight loads (city96's T5 encoder GGUF, clip_l.safetensors) and the VAE is ae.safetensors, so both sides run the
very same weights; everything in f32 on --device. The control image's VAE latents are the encoder's mean (diffusers samples them; the
engine takes the mean), patched in here so the references are deterministic.

FOLDER is a FLUX.1-dev diffusers folder without its transformer weights (configs, tokenizers, scheduler, text encoders, VAE).
Written to OUT:

  control.png / control              the Canny map of --image (centre crop, --size; cv2.Canny 100/200), [3, H, W] in [0, 1]
  noise                              unit Gaussian initial latents [1, 16, size/8, size/8] (seed 42)
  image / image_base                 the image ([3, H, W] in [0, 1]) with the ControlNet at --scale, and at scale 0 (the plain transformer)
  graph_*                            one ControlNet + transformer evaluation at --graph-size on seeded random inputs: graph_latent,
                                     graph_context, graph_pooled, graph_timestep (σ·1000), graph_guidance, graph_control_latent (the control
                                     image at --graph-size through the VAE encoder, model space), graph_scale, graph_out and graph_plain_out
                                     (the transformer alone), predictions unpacked to [1, 16, h, w]; XLabs ControlNets graph_control_image
                                     ([1, 3, g, g] in [0, 1]) instead of graph_control_latent; union ControlNets graph_mode (the --mode)

Usage: make-flux-controlnet-real-references.py FOLDER OUT --transformer-gguf FILE --t5-gguf FILE --clip-file FILE --vae-file FILE
       --controlnet DIR --image PHOTO [--size 768] [--steps 20] [--guidance 3.5] [--scale 0.6] [--mode N] [--graph-size 512] [--threads 48]
       [--device cpu --dequantize | --device cuda --offload] [--skip graph base image]
"""

import argparse
import importlib.util
import json
import os
import shutil
import tempfile

import numpy as np
import torch

PROMPT = "a gothic cathedral facade at golden hour, warm sunlight on carved stone, clear sky, detailed photograph"


def flux_references():
    """tools/make-flux-references.py as a module (its T5 GGUF loader)."""
    spec = importlib.util.spec_from_file_location("make_flux_references", os.path.join(os.path.dirname(os.path.abspath(__file__)), "make-flux-references.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dequantize(model, dtype):
    """Replaces the GGUF parameters by their dequantized values once (diffusers otherwise dequantizes every weight on every call: ~6 min per
    12B step on the CPU instead of ~1)."""
    from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear) and hasattr(child.weight, "quant_type"):
                linear = torch.nn.Linear(child.in_features, child.out_features, bias=child.bias is not None, dtype=dtype)
                linear.weight = torch.nn.Parameter(dequantize_gguf_tensor(child.weight).to(dtype), requires_grad=False)
                if child.bias is not None:
                    bias = dequantize_gguf_tensor(child.bias) if hasattr(child.bias, "quant_type") else child.bias.data
                    linear.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)
                setattr(parent, child_name, linear)
        for name, parameter in list(parent.named_parameters(recurse=False)):
            if hasattr(parameter, "quant_type"):
                setattr(parent, name, torch.nn.Parameter(dequantize_gguf_tensor(parameter).to(dtype), requires_grad=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("out")
    parser.add_argument("--transformer-gguf", required=True)
    parser.add_argument("--t5-gguf", required=True)
    parser.add_argument("--clip-file", required=True)
    parser.add_argument("--vae-file", required=True)
    parser.add_argument("--controlnet", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--scale", type=float, default=0.6)
    parser.add_argument("--mode", type=int, default=None, help="control mode of a union ControlNet (the model card's numbering)")
    parser.add_argument("--graph-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--dequantize", action="store_true", help="dequantize the GGUF transformer once (f32, ~48 GB of RAM; faster on the CPU)")
    parser.add_argument("--offload", action="store_true", help="CUDA with diffusers' model CPU offload (the GGUF stays quantized on the GPU)")
    parser.add_argument("--skip", nargs="*", default=[], help="parts to skip: graph base image")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    # Plain f32 products on CUDA (no TF32 in matmuls or convolutions).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    import cv2
    import PIL.Image
    from diffusers import (AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxControlNetModel, FluxControlNetPipeline, FluxPipeline,
                           FluxTransformer2DModel, GGUFQuantizationConfig)
    from diffusers.models.autoencoders import vae as vae_module
    from safetensors.torch import load_file

    vae_module.DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean
    dtype = torch.float32
    device = args.device
    reference = flux_references().Reference(args.out)

    config_dir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    os.makedirs(os.path.join(config_dir, "transformer"))
    shutil.copy(os.path.join(args.folder, "transformer", "config.json"), os.path.join(config_dir, "transformer", "config.json"))
    transformer = FluxTransformer2DModel.from_single_file(args.transformer_gguf, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                                                          torch_dtype=dtype, config=config_dir, subfolder="transformer")
    shutil.rmtree(config_dir)
    if args.dequantize:
        dequantize(transformer, dtype)
    vae = AutoencoderKL.from_single_file(args.vae_file, config=args.folder, subfolder="vae", torch_dtype=dtype)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.folder, subfolder="scheduler")
    controlnet = FluxControlNetModel.from_pretrained(args.controlnet, torch_dtype=dtype)
    xlabs = controlnet.input_hint_block is not None
    union = controlnet.union
    assert union == (args.mode is not None), "--mode is required for union ControlNets and only for them"
    pipe = FluxControlNetPipeline.from_pretrained(args.folder, transformer=transformer, vae=vae, scheduler=scheduler, controlnet=controlnet, torch_dtype=dtype)
    flux_references().load_t5_gguf(pipe.text_encoder_2, args.t5_gguf, dtype)
    state = {k.removeprefix("text_model.") if not any(n.startswith("text_model.") for n in pipe.text_encoder.state_dict()) else k: v.to(dtype)
             for k, v in load_file(args.clip_file).items()}
    missing = pipe.text_encoder.load_state_dict(state, strict=False)
    assert not [k for k in missing.missing_keys if "position_ids" not in k], missing.missing_keys
    if args.offload:
        # The ControlNet joins the offload chain (diffusers keeps it on the device otherwise): an f32 union ControlNet (12 GB) and the f32 T5
        # (19 GB) do not fit a 32 GB GPU together.
        pipe.model_cpu_offload_seq = "text_encoder->text_encoder_2->controlnet->transformer->vae"
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=False)

    size = args.size
    photo = PIL.Image.open(args.image).convert("RGB")
    side = min(photo.size)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    photo = photo.crop((left, top, left + side, top + side)).resize((size, size), PIL.Image.LANCZOS)
    edges = cv2.Canny(np.asarray(photo), 100, 200)
    pixels = np.repeat(edges[:, :, None], 3, axis=2)
    control = PIL.Image.fromarray(pixels)
    control.save(os.path.join(args.out, "control.png"))
    reference.add("control", torch.from_numpy(pixels).permute(2, 0, 1).to(torch.float32) / 255)
    reference.save({"prompt": PROMPT, "steps": args.steps, "guidance": args.guidance, "scale": args.scale, "width": size, "height": size,
                    "image": os.path.basename(args.image), "controlnet": os.path.basename(os.path.normpath(args.controlnet)),
                    "kind": "xlabs" if xlabs else "union" if union else "plain", **({"mode": args.mode} if union else {})})

    if "graph" not in args.skip:
        g = args.graph_size
        lh = lw = g // 8
        gen = torch.Generator().manual_seed(1)
        latent = torch.randn(1, 16, lh, lw, generator=gen)
        context = torch.randn(1, 512, 4096, generator=gen)
        pooled = torch.randn(1, 768, generator=gen)
        timestep = torch.tensor([0.75])
        guidance = torch.tensor([args.guidance])
        small = control.resize((g, g), PIL.Image.BILINEAR)
        control_pixels = pipe.image_processor.preprocess(small, height=g, width=g).to(device, dtype)
        img_ids = FluxPipeline._prepare_latent_image_ids(1, lh // 2, lw // 2, device, dtype)
        txt_ids = torch.zeros(512, 3, device=device, dtype=dtype)
        packed = FluxPipeline._pack_latents(latent, 1, 16, lh, lw).to(device, dtype)
        if xlabs:
            control_cond = control_pixels
        else:
            control_latent = (pipe.vae.encode(control_pixels).latent_dist.mean - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
            control_cond = FluxPipeline._pack_latents(control_latent, 1, 16, lh, lw)
        common = dict(encoder_hidden_states=context.to(device, dtype), pooled_projections=pooled.to(device, dtype), timestep=timestep.to(device, dtype),
                      img_ids=img_ids, txt_ids=txt_ids, guidance=guidance.to(device, dtype), return_dict=False)
        mode = dict(controlnet_mode=torch.tensor([[args.mode]], device=device, dtype=torch.long)) if union else {}
        block, single = pipe.controlnet(hidden_states=packed, controlnet_cond=control_cond, conditioning_scale=args.scale, **mode, **common)
        out = pipe.transformer(packed, controlnet_block_samples=block, controlnet_single_block_samples=single, controlnet_blocks_repeat=xlabs,
                               **common)[0]
        plain = pipe.transformer(packed, **common)[0]
        reference.add("graph_latent", latent)
        reference.add("graph_context", context)
        reference.add("graph_pooled", pooled)
        reference.add("graph_timestep", timestep * 1000)
        reference.add("graph_guidance", guidance)
        if xlabs:
            reference.add("graph_control_image", (control_pixels.float().cpu() + 1) / 2)
        else:
            reference.add("graph_control_latent", control_latent)
        if union:
            reference.add("graph_mode", torch.tensor([float(args.mode)]))
        reference.add("graph_scale", torch.tensor([args.scale]))
        reference.add("graph_out", FluxPipeline._unpack_latents(out.float().cpu(), g, g, 8))
        reference.add("graph_plain_out", FluxPipeline._unpack_latents(plain.float().cpu(), g, g, 8))
        reference.save({"graph_size": g})

    noise = torch.randn(1, 16, size // 8, size // 8, generator=torch.Generator().manual_seed(42))
    reference.add("noise", noise)
    packed = FluxPipeline._pack_latents(noise, 1, 16, size // 8, size // 8).to(device, dtype)
    mode_kwargs = dict(control_mode=args.mode) if union else {}
    kwargs = dict(height=size, width=size, num_inference_steps=args.steps, guidance_scale=args.guidance, max_sequence_length=512, output_type="pt")
    if "image" not in args.skip:
        image = pipe(PROMPT, control_image=control, controlnet_conditioning_scale=args.scale, latents=packed.clone(), **mode_kwargs, **kwargs).images[0]
        reference.add("image", image)
        reference.save({"timesteps": [float(t) for t in pipe.scheduler.timesteps]})
    if "base" not in args.skip:
        # Scale 0: the transformer plus zero residuals, i.e. FluxPipeline's image (and the pipeline keeps its offload hooks).
        reference.add("image_base", pipe(PROMPT, control_image=control, controlnet_conditioning_scale=0.0, latents=packed.clone(), **mode_kwargs,
                                          **kwargs).images[0])
    print("written to", args.out)


if __name__ == "__main__":
    main()
