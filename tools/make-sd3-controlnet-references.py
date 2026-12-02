#!/usr/bin/env python3
"""Tiny random SD3 ControlNets (diffusers SD3ControlNetModel) for the tiny SD3 / SD3.5 pipelines, with StableDiffusion3ControlNetPipeline references (#784).

Written under ROOT (default ~/models/sd3/tiny-random-sd3), next to tools/make-tiny-sd3.py's sd3/ and sd35/ (which must exist):

  sd3/controlnet-instantx/   InstantX layout (SD3-Controlnet-Canny / -Pose / -Tile): joint-attention blocks (2 of the transformer's 3), its own
                             patch + position embedding and text projection, force_zeros_for_pooled_projection (zero pooled text, control
                             latents without the VAE shift)
    reference/               image_full (scale 0.7), image_range (scale 1.0 on the first half of the steps), image_base (no ControlNet)
  sd35/controlnet-large/     SD3.5 Large layout (stable-diffusion-3.5-large-controlnet-*): image-only SD3SingleTransformerBlocks (2), no patch /
                             position embedding (use_pos_embed false: the pipeline lends it the transformer's), no text projection
                             (joint_attention_dim null), pooled text and shifted control latents (force_zeros_for_pooled_projection false)
    reference/               image_full, image_range, image_base as above
  sd35/controlnet-large2/    a second SD3.5 Large-style ControlNet (3 blocks, other weights)
  sd35/controlnet-multi/reference/
                             image_pair: SD3MultiControlNetModel([controlnet-large/, controlnet-large2/]), control.png at 0.7 + control2.png at 0.5

  sd3/controlnet-inpaint/    alimama-creative/SD3-Controlnet-Inpainting layout (#842): the InstantX layout with extra_conditioning_channels 1 (the
                             control embedding takes the masked image's latents and the inverted mask)
    reference/               StableDiffusion3ControlNetInpaintingPipeline with image.png + mask.png (white = regenerate): image_full (scale 0.7),
                             image_range (scale 1.0 on the first half of the steps), image_base (no ControlNet)

Every ControlNet is random (the transformer's matching weights plus noise, as from_transformer copies them), its zero-initialised parts
included, so that the control image changes the result. The control latents are the VAE encoder's mean (diffusers samples them; the engine
takes the mean), patched in here so the references are deterministic. Requires torch, diffusers (0.43) and safetensors.
"""

import argparse
import json
import os

import numpy as np
import torch

STEPS = 4
GUIDANCE = 5.0
HEIGHT = 64
WIDTH = 96
PROMPT = "a photograph of an astronaut riding a horse on the moon, detailed, 8k"
T5_LENGTH = 256


def save_ref(folder, name, tensor, index):
    os.makedirs(folder, exist_ok=True)
    array = tensor.detach().to(torch.float32).cpu().numpy()
    array.astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(array.shape)


def control_images():
    import PIL.Image
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    first = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    first[..., 0] = ((x // 8) % 2) * 255
    first[..., 1] = (((x - WIDTH / 2) ** 2 + (y - HEIGHT / 2) ** 2) < 20 ** 2) * 255
    first[..., 2] = (y * 255 // HEIGHT).astype(np.uint8)
    second = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    second[..., 0] = (((x // 16) + (y // 16)) % 2) * 255
    second[..., 1] = (x * 255 // WIDTH).astype(np.uint8)
    second[..., 2] = ((np.abs(x - y) < 6) * 255).astype(np.uint8)
    return PIL.Image.fromarray(first), PIL.Image.fromarray(second)


def randomize(module, seed, std=0.05):
    torch.manual_seed(seed)
    for p in module.parameters():
        p.add_(torch.randn_like(p) * std)


def inpaint_inputs():
    import PIL.Image
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[..., 0] = (x * 255 // WIDTH).astype(np.uint8)
    image[..., 1] = ((((x // 12) + (y // 12)) % 2) * 200 + 30).astype(np.uint8)
    image[..., 2] = (((x - 30) ** 2 + (y - 40) ** 2 < 18 ** 2) * 255).astype(np.uint8)
    mask = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    # A rectangle off the 8-pixel grid, so that the latent mask's nearest sampling matters.
    mask[13:45, 37:75] = 255
    return PIL.Image.fromarray(image), PIL.Image.fromarray(mask)


def controlnet(transformer, seed, layers, large, extra_channels=0):
    from diffusers import SD3ControlNetModel
    c = transformer.config
    common = dict(sample_size=c.sample_size, patch_size=c.patch_size, in_channels=c.in_channels, num_layers=layers,
                  attention_head_dim=c.attention_head_dim, num_attention_heads=c.num_attention_heads,
                  caption_projection_dim=c.caption_projection_dim, pooled_projection_dim=c.pooled_projection_dim, out_channels=c.out_channels)
    if large:
        net = SD3ControlNetModel(**common, joint_attention_dim=None, pos_embed_max_size=None, pos_embed_type=None, use_pos_embed=False,
                                 qk_norm=None, dual_attention_layers=(), force_zeros_for_pooled_projection=False)
    else:
        net = SD3ControlNetModel(**common, joint_attention_dim=c.joint_attention_dim, pos_embed_max_size=c.pos_embed_max_size,
                                 qk_norm=c.qk_norm, dual_attention_layers=tuple(c.dual_attention_layers), extra_conditioning_channels=extra_channels)
    # The transformer's embedders and first blocks where the shapes agree (from_transformer), then random offsets everywhere.
    own = net.state_dict()
    net.load_state_dict({k: v for k, v in transformer.state_dict().items() if k in own and own[k].shape == v.shape}, strict=False)
    randomize(net, seed)
    return net.eval()


def pipeline(base, net):
    from diffusers import StableDiffusion3ControlNetPipeline
    pipe = StableDiffusion3ControlNetPipeline(transformer=base.transformer, scheduler=base.scheduler, vae=base.vae, text_encoder=base.text_encoder,
                                              tokenizer=base.tokenizer, text_encoder_2=base.text_encoder_2, tokenizer_2=base.tokenizer_2,
                                              text_encoder_3=base.text_encoder_3, tokenizer_3=base.tokenizer_3, controlnet=net)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.expanduser("~/models/sd3/tiny-random-sd3"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    from diffusers import SD3MultiControlNetModel, StableDiffusion3Pipeline
    from diffusers.models.autoencoders import vae as vae_module

    # Deterministic control latents: the encoder's mean, as the engine encodes images.
    vae_module.DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean
    first, second = control_images()
    kwargs = dict(height=HEIGHT, width=WIDTH, num_inference_steps=STEPS, guidance_scale=GUIDANCE, output_type="pt", max_sequence_length=T5_LENGTH)
    settings = {"full": {"scale": 0.7, "start": 0.0, "end": 1.0}, "range": {"scale": 1.0, "start": 0.0, "end": 0.5}}

    for variant, name, large, seed in [("sd3", "controlnet-instantx", False, 11), ("sd35", "controlnet-large", True, 12)]:
        base = StableDiffusion3Pipeline.from_pretrained(os.path.join(args.root, variant, "diffusers"), torch_dtype=torch.float32)
        base.set_progress_bar_config(disable=True)
        noise = torch.randn(1, 16, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(42))
        net = controlnet(base.transformer, seed, 2, large)
        out = os.path.join(args.root, variant, name)
        net.save_pretrained(out, safe_serialization=True)
        pipe = pipeline(base, net)
        index = {}
        ref = os.path.join(out, "reference")
        save_ref(ref, "noise", noise, index)
        first.save(os.path.join(ref, "control.png"))
        save_ref(ref, "image_base", base(PROMPT, latents=noise.clone(), **kwargs).images[0], index)
        for run, s in settings.items():
            image = pipe(PROMPT, control_image=first, controlnet_conditioning_scale=s["scale"], control_guidance_start=s["start"],
                         control_guidance_end=s["end"], latents=noise.clone(), **kwargs).images[0]
            save_ref(ref, "image_" + run, image, index)
        with open(os.path.join(ref, "index.json"), "w") as f:
            json.dump({"tensors": index, "prompt": PROMPT, "steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT, "width": WIDTH, **settings}, f, indent=1)
        print("written", out)

        if large:
            net2 = controlnet(base.transformer, 13, 3, True)
            net2.save_pretrained(os.path.join(args.root, variant, "controlnet-large2"), safe_serialization=True)
            multi = pipeline(base, SD3MultiControlNetModel([net, net2]))
            index = {}
            ref = os.path.join(args.root, variant, "controlnet-multi", "reference")
            save_ref(ref, "noise", noise, index)
            first.save(os.path.join(ref, "control.png"))
            second.save(os.path.join(ref, "control2.png"))
            image = multi(PROMPT, control_image=[first, second], controlnet_conditioning_scale=[0.7, 0.5], control_guidance_start=[0.0, 0.0],
                          control_guidance_end=[1.0, 1.0], latents=noise.clone(), **kwargs).images[0]
            save_ref(ref, "image_pair", image, index)
            with open(os.path.join(ref, "index.json"), "w") as f:
                json.dump({"tensors": index, "prompt": PROMPT, "steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT, "width": WIDTH,
                           "pair": {"scales": [0.7, 0.5]}}, f, indent=1)
            print("written", ref)

    # The inpainting ControlNet (alimama-creative layout) on the tiny SD3 pipeline.
    from diffusers import StableDiffusion3ControlNetInpaintingPipeline
    base = StableDiffusion3Pipeline.from_pretrained(os.path.join(args.root, "sd3", "diffusers"), torch_dtype=torch.float32)
    base.set_progress_bar_config(disable=True)
    noise = torch.randn(1, 16, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(42))
    net = controlnet(base.transformer, 14, 2, False, extra_channels=1)
    out = os.path.join(args.root, "sd3", "controlnet-inpaint")
    net.save_pretrained(out, safe_serialization=True)
    pipe = StableDiffusion3ControlNetInpaintingPipeline(transformer=base.transformer, scheduler=base.scheduler, vae=base.vae,
                                                        text_encoder=base.text_encoder, tokenizer=base.tokenizer, text_encoder_2=base.text_encoder_2,
                                                        tokenizer_2=base.tokenizer_2, text_encoder_3=base.text_encoder_3, tokenizer_3=base.tokenizer_3,
                                                        controlnet=net)
    pipe.set_progress_bar_config(disable=True)
    image, mask = inpaint_inputs()
    index = {}
    ref = os.path.join(out, "reference")
    save_ref(ref, "noise", noise, index)
    image.save(os.path.join(ref, "image.png"))
    mask.save(os.path.join(ref, "mask.png"))
    save_ref(ref, "image_base", base(PROMPT, latents=noise.clone(), **kwargs).images[0], index)
    for run, s in settings.items():
        result = pipe(PROMPT, control_image=image, control_mask=mask, controlnet_conditioning_scale=s["scale"], control_guidance_start=s["start"],
                      control_guidance_end=s["end"], latents=noise.clone(), **kwargs).images[0]
        save_ref(ref, "image_" + run, result, index)
    with open(os.path.join(ref, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT, "width": WIDTH, **settings}, f, indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
