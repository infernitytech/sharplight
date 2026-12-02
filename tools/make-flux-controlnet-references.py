#!/usr/bin/env python3
"""Creates a tiny random FLUX ControlNet for the tiny FLUX.1-dev pipeline and diffusers FluxControlNetPipeline reference images.

The ControlNet is a diffusers FluxControlNetModel initialised as from_transformer does (the transformer's embedders and its first blocks: 1 dual-stream and 1
single-stream block, the InstantX layout) with random weights everywhere, its zero-initialised residual projections and control-latent
embedder included, so that the control image changes the result.

Written to OUT (default ~/models/flux/tiny-random-flux/controlnet):

  config.json, diffusion_pytorch_model.safetensors     the ControlNet (diffusers' layout)
  reference/{noise,control,image_base,image_full,image_range}.f32 + index.json, reference/control.png

image_full: control scale 0.7 on every step; image_range: control scale 1.0 on the first half of the steps (control_guidance_end 0.5);
image_base: the pipeline without the ControlNet. The control image's VAE latents are the encoder's mean (diffusers samples them; the
engine takes the mean), patched in here so the references are deterministic.

Requires torch, diffusers and safetensors and the tiny FLUX pipelines (tools/make-tiny-flux.py).
"""

import argparse
import json
import os

import numpy as np
import torch

SCALE = 0.7
STEPS = 4
GUIDANCE = 3.5
HEIGHT = 64
WIDTH = 96


def save_ref(folder, name, tensor, index):
    os.makedirs(folder, exist_ok=True)
    array = tensor.detach().to(torch.float32).cpu().numpy()
    array.astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(array.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", default=os.path.expanduser("~/models/flux/tiny-random-flux/dev"))
    parser.add_argument("--out", default=os.path.expanduser("~/models/flux/tiny-random-flux/controlnet"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    from diffusers import FluxControlNetModel, FluxControlNetPipeline, FluxPipeline
    from diffusers.models.autoencoders import vae as vae_module
    import PIL.Image

    # Deterministic control latents: the encoder's mean, as the engine encodes images.
    vae_module.DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean

    base = FluxPipeline.from_pretrained(os.path.join(args.pipeline, "diffusers"), torch_dtype=torch.float32)
    base.set_progress_bar_config(disable=True)
    torch.manual_seed(5)
    c = base.transformer.config
    controlnet = FluxControlNetModel(patch_size=c.patch_size, in_channels=c.in_channels, num_layers=1, num_single_layers=1,
                                     attention_head_dim=c.attention_head_dim, num_attention_heads=c.num_attention_heads,
                                     joint_attention_dim=c.joint_attention_dim, pooled_projection_dim=c.pooled_projection_dim,
                                     guidance_embeds=c.guidance_embeds, axes_dims_rope=c.axes_dims_rope)
    # The transformer's embedders and first blocks (diffusers' from_transformer), then random offsets everywhere.
    controlnet.load_state_dict(base.transformer.state_dict(), strict=False)
    for p in controlnet.parameters():
        p.add_(torch.randn_like(p) * 0.05)
    controlnet.eval()
    controlnet.save_pretrained(args.out, safe_serialization=True)

    pipe = FluxControlNetPipeline(scheduler=base.scheduler, vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer,
                                  text_encoder_2=base.text_encoder_2, tokenizer_2=base.tokenizer_2, transformer=base.transformer,
                                  controlnet=controlnet)
    pipe.set_progress_bar_config(disable=True)
    with open(os.path.join(args.pipeline, "reference", "index.json")) as f:
        prompt = json.load(f)["prompt"]

    index = {}
    ref = os.path.join(args.out, "reference")
    noise = torch.randn(1, 16, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(42))
    save_ref(ref, "noise", noise, index)
    packed = FluxPipeline._pack_latents(noise, 1, 16, HEIGHT // 8, WIDTH // 8)
    # A control image with structure (stripes and a disc) at the output size, so no resize is involved.
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    pixels[..., 0] = ((x // 8) % 2) * 255
    pixels[..., 1] = (((x - WIDTH / 2) ** 2 + (y - HEIGHT / 2) ** 2) < 20 ** 2) * 255
    pixels[..., 2] = (y * 255 // HEIGHT).astype(np.uint8)
    control = PIL.Image.fromarray(pixels)
    save_ref(ref, "control", torch.from_numpy(pixels).permute(2, 0, 1).to(torch.float32) / 255, index)
    control.save(os.path.join(ref, "control.png"))
    kwargs = dict(height=HEIGHT, width=WIDTH, num_inference_steps=STEPS, guidance_scale=GUIDANCE, output_type="pt", max_sequence_length=512)
    save_ref(ref, "image_base", base(prompt=prompt, latents=packed.clone(), **kwargs).images[0], index)
    full = pipe(prompt=prompt, control_image=control, controlnet_conditioning_scale=SCALE, latents=packed.clone(), **kwargs).images[0]
    save_ref(ref, "image_full", full, index)
    ranged = pipe(prompt=prompt, control_image=control, controlnet_conditioning_scale=1.0, control_guidance_end=0.5, latents=packed.clone(),
                  **kwargs).images[0]
    save_ref(ref, "image_range", ranged, index)
    with open(os.path.join(ref, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": prompt, "steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT, "width": WIDTH,
                   "full": {"scale": SCALE, "start": 0.0, "end": 1.0}, "range": {"scale": 1.0, "start": 0.0, "end": 0.5}}, f, indent=1)
    print("written", args.out)


if __name__ == "__main__":
    main()
