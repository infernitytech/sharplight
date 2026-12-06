#!/usr/bin/env python3
"""Writes diffusers StableDiffusion3ControlNetPipeline references of a real SD3 ControlNet (#840): InstantX/SD3-Controlnet-Canny on SD3 Medium,
stabilityai/stable-diffusion-3.5-large-controlnet-canny / -depth on SD3.5 Large.

FOLDER is an SD3 diffusers folder (configs, tokenizers, scheduler, text encoders, VAE; its transformer weights unless --transformer-gguf
replaces them by a transformer-only GGUF such as city96's sd3.5_large-Q8_0.gguf, dequantized by diffusers on every call), so both sides run
the very same weights; everything in f32 (no TF32). The text encoders run on the CPU (prompt embeddings once), the transformer, the
ControlNet and the VAE on --device. The control image's VAE latents are the encoder's mean (diffusers samples them; the engine takes the
mean), patched in here so the references are deterministic. The control image is used as given (centre crop, resized to --size with
Lanczos) through the pipeline's default image processor (2x − 1 into the VAE encoder); with --control-encoding half-byte-range (#1744) through
the SD3.5 Large Canny model card's SD3CannyImageProcessor instead (no normalisation, then x · 255 · 0.5 + 0.5: values in [0.5, 128] into the
VAE encoder, as Stability AI's sd3_infer.py does for its canny ControlNet, control_type 1; the engine's ControlImageEncoding.HalfByteRange).
Only the control image's preprocessing is swapped: the card's example replaces the pipeline's whole image processor, whose postprocess then
skips the denormalisation of the decoded image too (do_normalize False), which is not what the card's sample result shows.

Written to OUT:

  control.png / control              the control image at --size, [3, H, W] in [0, 1] (with --mask: the image to inpaint, and mask.png)
  noise                              unit Gaussian initial latents [1, 16, size/8, size/8] (seed 42)
  image / image_base                 the image ([3, H, W] in [0, 1]) with the ControlNet at --scale, and at scale 0 (the plain transformer)
  graph_*                            one ControlNet + transformer evaluation at --graph-size: graph_latent (the control latents noised to σ 0.75),
                                     graph_context / graph_pooled (the prompt's, [1, 77 + 256, 4096] / [1, 2048]), graph_timestep (σ·1000), graph_control_latent (the
                                     control image at --graph-size through the VAE encoder, model space (mean − shift) · scale, whatever the
                                     ControlNet's force_zeros_for_pooled_projection; with --mask the masked image's latents and the inverted
                                     mask, [1, 17, h, w]), graph_scale, graph_out and graph_plain_out (the
                                     transformer alone)

Usage: make-sd3-controlnet-real-references.py FOLDER OUT --controlnet DIR --control IMAGE --prompt TEXT [--mask IMAGE] [--transformer-gguf FILE]
       [--size 1024] [--steps 28] [--guidance 5] [--scale 0.7] [--graph-size 512] [--device cuda] [--skip graph base image]
       [--control-encoding signed|half-byte-range]
"""

import argparse
import importlib.util
import os

import numpy as np
import torch

T5_LENGTH = 256


def sd3_references():
    """tools/make-sd3-references.py as a module (its Reference writer)."""
    spec = importlib.util.spec_from_file_location("make_sd3_references", os.path.join(os.path.dirname(os.path.abspath(__file__)), "make-sd3-references.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("out")
    parser.add_argument("--controlnet", required=True)
    parser.add_argument("--control", required=True, help="the control image (Canny map, depth map, ...), used as given")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mask", default=None, help="an inpainting ControlNet (alimama-creative/SD3-Controlnet-Inpainting): --control is the "
                        "image to inpaint, --mask its mask (white = regenerate); StableDiffusion3ControlNetInpaintingPipeline")
    parser.add_argument("--transformer-gguf", default=None)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--scale", type=float, default=0.7)
    parser.add_argument("--graph-size", type=int, default=512)
    parser.add_argument("--control-encoding", choices=["signed", "half-byte-range"], default="signed",
                        help="how the control image goes into the VAE encoder: signed = 2x - 1 (the pipeline's processor), half-byte-range = "
                        "x * 255 * 0.5 + 0.5 (the SD3.5 Large Canny card's SD3CannyImageProcessor, sd3_infer.py's canny)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--skip", nargs="*", default=[], help="parts to skip: graph base image")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    import PIL.Image
    from diffusers import SD3ControlNetModel, StableDiffusion3ControlNetInpaintingPipeline, StableDiffusion3ControlNetPipeline
    from diffusers.models.autoencoders import vae as vae_module

    vae_module.DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean
    dtype = torch.float32
    device = args.device
    reference = sd3_references().Reference(args.out)

    extra = {}
    if args.transformer_gguf:
        from diffusers import GGUFQuantizationConfig, SD3Transformer2DModel
        extra["transformer"] = SD3Transformer2DModel.from_single_file(
            args.transformer_gguf, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), torch_dtype=dtype,
            config=args.folder, subfolder="transformer")
    controlnet = SD3ControlNetModel.from_pretrained(args.controlnet, torch_dtype=dtype)
    pipeline = StableDiffusion3ControlNetInpaintingPipeline if args.mask else StableDiffusion3ControlNetPipeline
    pipe = pipeline.from_pretrained(args.folder, controlnet=controlnet, torch_dtype=dtype, **extra)
    config = pipe.controlnet.config
    # The inpainting pipeline always zeroes the ControlNet's pooled text.
    zero_pooled = config.force_zeros_for_pooled_projection or bool(args.mask)
    joint = config.joint_attention_dim is not None

    # Prompt embeddings once on the CPU; without its text encoders the pipeline runs on the transformer's device.
    embeds = pipe.encode_prompt(args.prompt, None, None, device="cpu", do_classifier_free_guidance=True, max_sequence_length=T5_LENGTH)
    embeds = [e.to(device, dtype) for e in embeds]
    pipe.text_encoder = pipe.text_encoder_2 = pipe.text_encoder_3 = None
    pipe.transformer.to(device)
    pipe.controlnet.to(device)
    pipe.vae.to(device)
    pipe.set_progress_bar_config(disable=False)
    if args.control_encoding == "half-byte-range":
        if args.mask:
            parser.error("--control-encoding half-byte-range is for control images, not inpainting ControlNets")
        from diffusers.image_processor import VaeImageProcessor

        # The card's SD3CannyImageProcessor for the control image only (pipe.image_processor.preprocess is what prepare_image and the graph
        # inputs below call; its postprocess stays the default one).
        card = VaeImageProcessor(vae_scale_factor=pipe.vae_scale_factor, do_normalize=False)
        pipe.image_processor.preprocess = lambda image, **kwargs: card.preprocess(image, **kwargs) * 255 * 0.5 + 0.5

    size = args.size

    def square(path, resample):
        photo = PIL.Image.open(path).convert("RGB")
        side = min(photo.size)
        left, top = (photo.width - side) // 2, (photo.height - side) // 2
        photo = photo.crop((left, top, left + side, top + side))
        return photo if photo.size == (size, size) else photo.resize((size, size), resample)

    control = square(args.control, PIL.Image.LANCZOS)
    control.save(os.path.join(args.out, "control.png"))
    mask = None
    if args.mask:
        mask = square(args.mask, PIL.Image.NEAREST)
        mask.save(os.path.join(args.out, "mask.png"))
    reference.add("control", torch.from_numpy(np.asarray(control).copy()).permute(2, 0, 1).to(torch.float32) / 255)
    reference.save({"prompt": args.prompt, "steps": args.steps, "guidance": args.guidance, "scale": args.scale, "width": size, "height": size,
                    "control_source": os.path.basename(args.control), "t5_length": T5_LENGTH, "zero_pooled": zero_pooled,
                    "control_encoding": args.control_encoding})

    if "graph" not in args.skip:
        # Realistic inputs (on random latents and text the ControlNets move the prediction by ~1e-4 only): the prompt's embeddings and the
        # control image's own latents noised to σ = 0.75 (seed 1).
        g = args.graph_size
        gen = torch.Generator().manual_seed(1)
        context = embeds[0].float().cpu()
        pooled = embeds[2].float().cpu()
        timestep = torch.tensor([750.0])
        small = control.resize((g, g), PIL.Image.LANCZOS)
        pixels = pipe.image_processor.preprocess(small, height=g, width=g).to(device, dtype)
        mean = pipe.vae.encode(pixels).latent_dist.mean
        shift, scaling = pipe.vae.config.shift_factor, pipe.vae.config.scaling_factor
        control_latent = (mean - shift) * scaling
        latent = 0.25 * control_latent.float().cpu() + 0.75 * torch.randn(1, 16, g // 8, g // 8, generator=gen)
        if mask is not None:
            # The masked image's shifted latents and the inverted mask, as the inpainting pipeline builds them.
            cond = pipe.prepare_image_with_mask(small, mask.resize((g, g), PIL.Image.NEAREST), g, g, 1, 1, device, dtype)
            control_latent = cond
        else:
            # As the pipeline encodes them: ControlNets with zero pooled text get the latents without the VAE shift.
            cond = mean * scaling if zero_pooled else control_latent
        common = dict(timestep=timestep.to(device, dtype), return_dict=False)
        x = latent.to(device, dtype)
        ctx = context.to(device, dtype)
        pool = pooled.to(device, dtype)
        blocks = pipe.controlnet(hidden_states=x, encoder_hidden_states=ctx if joint else None,
                                 pooled_projections=torch.zeros_like(pool) if zero_pooled else pool, controlnet_cond=cond,
                                 conditioning_scale=args.scale, **common)[0]
        out = pipe.transformer(x, encoder_hidden_states=ctx, pooled_projections=pool, block_controlnet_hidden_states=blocks, **common)[0]
        plain = pipe.transformer(x, encoder_hidden_states=ctx, pooled_projections=pool, **common)[0]
        reference.add("graph_latent", latent)
        reference.add("graph_context", context)
        reference.add("graph_pooled", pooled)
        reference.add("graph_timestep", timestep)
        reference.add("graph_control_latent", control_latent)
        reference.add("graph_scale", torch.tensor([args.scale]))
        reference.add("graph_out", out)
        reference.add("graph_plain_out", plain)
        reference.save({"graph_size": g})

    noise = torch.randn(1, 16, size // 8, size // 8, generator=torch.Generator().manual_seed(42))
    reference.add("noise", noise)
    kwargs = dict(prompt_embeds=embeds[0], negative_prompt_embeds=embeds[1], pooled_prompt_embeds=embeds[2], negative_pooled_prompt_embeds=embeds[3],
                  height=size, width=size, num_inference_steps=args.steps, guidance_scale=args.guidance, output_type="pt")
    if mask is not None:
        kwargs["control_mask"] = mask
    if "image" not in args.skip:
        image = pipe(control_image=control, controlnet_conditioning_scale=args.scale, latents=noise.to(device, dtype), **kwargs).images[0]
        reference.add("image", image)
        reference.save({"timesteps": [float(t) for t in pipe.scheduler.timesteps]})
    if "base" not in args.skip:
        # Scale 0: the transformer plus zero residuals, i.e. StableDiffusion3Pipeline's image.
        reference.add("image_base", pipe(control_image=control, controlnet_conditioning_scale=0.0, latents=noise.to(device, dtype), **kwargs).images[0])
    print("written to", args.out)


if __name__ == "__main__":
    main()
