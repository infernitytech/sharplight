#!/usr/bin/env python3
"""Two tiny random SD 1.5 ControlNets (diffusers ControlNetModel.from_unet on tools/make-tiny-diffusion-models.py's tiny UNet) with
StableDiffusionControlNetPipeline references, single and as a multi-ControlNet set (diffusers MultiControlNetModel; #841).

Written under ROOT (default ~/models/sd/tiny-random-sd, which must hold diffusers/ from make-tiny-diffusion-models.py):

  controlnet/                  the first ControlNet (diffusers folder)
  controlnet2/                 the second ControlNet (other random weights)
  controlnet-reference/        control.png, control2.png (the control images at the output size), noise [1, 4, h, w] and the images
                               [3, H, W] in [0, 1], all Euler from that noise:
    image_base                 no ControlNet
    image_single               controlnet/ alone on control.png at scale 0.8
    image_pair                 MultiControlNetModel([controlnet/, controlnet2/]): control.png at 0.8 + control2.png at 0.6
    image_range                the same pair, the first on the first half of the steps, the second from a quarter of the steps on
                               (per-net control_guidance_start / _end)
    unet_*                     one denoise_control evaluation on seeded random inputs (2 rows, both ControlNets, per-row scales
                               [[0.8, 0.6], [0.4, 1.2]]): unet_latent, unet_timestep, unet_context, unet_control [2, 6, H, W] (each row's two
                               control images, channels concatenated), unet_scale [2, 2], unet_out

Every ControlNet is the UNet's down half plus random offsets everywhere (its zero convolutions included), so that the control images change
the result. Requires torch and diffusers (0.43).
"""

import argparse
import json
import os

import numpy as np
import torch

STEPS = 4
GUIDANCE = 6.0
HEIGHT = 64
WIDTH = 128
PROMPT = "a photo of a cat"
NEGATIVE = "blurry"


def save_ref(folder, name, tensor, index):
    os.makedirs(folder, exist_ok=True)
    array = tensor.detach().to(torch.float32).cpu().contiguous().numpy()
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
    second[..., 2] = ((np.abs(x - 2 * y) < 6) * 255).astype(np.uint8)
    return PIL.Image.fromarray(first), PIL.Image.fromarray(second)


def controlnet(unet, seed, std=0.05):
    from diffusers import ControlNetModel
    net = ControlNetModel.from_unet(unet)
    torch.manual_seed(seed)
    for p in net.parameters():
        p.add_(torch.randn_like(p) * std)
    return net.eval()


def pixels(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.expanduser("~/models/sd/tiny-random-sd"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    from diffusers import EulerDiscreteScheduler, StableDiffusionControlNetPipeline, StableDiffusionPipeline
    from diffusers.models.controlnets import MultiControlNetModel

    base = StableDiffusionPipeline.from_pretrained(os.path.join(args.root, "diffusers"), torch_dtype=torch.float32, safety_checker=None,
                                                   requires_safety_checker=False)
    base.scheduler = EulerDiscreteScheduler.from_config(base.scheduler.config)
    base.set_progress_bar_config(disable=True)
    net = controlnet(base.unet, 21)
    net2 = controlnet(base.unet, 22)
    net.save_pretrained(os.path.join(args.root, "controlnet"), safe_serialization=True)
    net2.save_pretrained(os.path.join(args.root, "controlnet2"), safe_serialization=True)

    def pipeline(controlnets):
        pipe = StableDiffusionControlNetPipeline(vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer, unet=base.unet,
                                                 controlnet=controlnets, scheduler=base.scheduler, safety_checker=None, feature_extractor=None,
                                                 requires_safety_checker=False)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    first, second = control_images()
    ref = os.path.join(args.root, "controlnet-reference")
    index = {}
    noise = torch.randn(1, 4, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(42))
    save_ref(ref, "noise", noise, index)
    first.save(os.path.join(ref, "control.png"))
    second.save(os.path.join(ref, "control2.png"))
    kwargs = dict(negative_prompt=NEGATIVE, height=HEIGHT, width=WIDTH, num_inference_steps=STEPS, guidance_scale=GUIDANCE, output_type="pt")
    save_ref(ref, "image_base", base(PROMPT, latents=noise.clone(), **kwargs).images[0], index)
    save_ref(ref, "image_single", pipeline(net)(PROMPT, image=first, controlnet_conditioning_scale=0.8, latents=noise.clone(), **kwargs).images[0], index)
    multi = pipeline(MultiControlNetModel([net, net2]))
    save_ref(ref, "image_pair", multi(PROMPT, image=[first, second], controlnet_conditioning_scale=[0.8, 0.6], latents=noise.clone(), **kwargs).images[0], index)
    save_ref(ref, "image_range", multi(PROMPT, image=[first, second], controlnet_conditioning_scale=[0.8, 0.6], control_guidance_start=[0.0, 0.25],
                                       control_guidance_end=[0.5, 1.0], latents=noise.clone(), **kwargs).images[0], index)

    # One denoiser evaluation with both ControlNets: per row each net's residuals at its own scale, summed (MultiControlNetModel.forward).
    generator = torch.Generator().manual_seed(11)
    rows = 2
    latent = torch.randn(rows, 4, HEIGHT // 8, WIDTH // 8, generator=generator)
    timestep = torch.tensor([801.0, 801.0])
    context = torch.randn(rows, 77, base.unet.config.cross_attention_dim, generator=generator)
    images = [pixels(first), pixels(second)]
    scales = [[0.8, 0.6], [0.4, 1.2]]
    downs, mids = [], []
    for row in range(rows):
        down, mid = None, None
        for k, model in enumerate([net, net2]):
            d, m = model(latent[row:row + 1], timestep[row:row + 1], encoder_hidden_states=context[row:row + 1], controlnet_cond=images[k],
                         conditioning_scale=scales[row][k], return_dict=False)
            down = list(d) if down is None else [a + b for a, b in zip(down, d)]
            mid = m if mid is None else mid + m
        downs.append(down)
        mids.append(mid)
    down = [torch.cat([downs[r][i] for r in range(rows)]) for i in range(len(downs[0]))]
    out = base.unet(latent, timestep, encoder_hidden_states=context, down_block_additional_residuals=down,
                    mid_block_additional_residual=torch.cat(mids)).sample
    save_ref(ref, "unet_latent", latent, index)
    save_ref(ref, "unet_timestep", timestep, index)
    save_ref(ref, "unet_context", context, index)
    save_ref(ref, "unet_control", torch.cat(images, dim=1).repeat(rows, 1, 1, 1), index)
    save_ref(ref, "unet_scale", torch.tensor(scales), index)
    save_ref(ref, "unet_out", out, index)

    with open(os.path.join(ref, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "negative_prompt": NEGATIVE, "steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT,
                   "width": WIDTH, "single": {"scale": 0.8}, "pair": {"scales": [0.8, 0.6]},
                   "range": {"scales": [0.8, 0.6], "starts": [0.0, 0.25], "ends": [0.5, 1.0]}}, f, indent=1)
    print("written", ref)


if __name__ == "__main__":
    main()
