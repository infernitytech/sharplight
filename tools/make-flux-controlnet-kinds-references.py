#!/usr/bin/env python3
"""Tiny random FLUX ControlNets of the kinds beyond #18's plain InstantX layout, with diffusers FluxControlNetPipeline references (#721).

Written under ROOT (default ~/models/flux/tiny-random-flux), next to make-flux-controlnet-references.py's controlnet/ (which must exist):

  controlnet-union/      union ControlNet (num_mode 4: controlnet_mode_embedder; 1 dual- + 1 single-stream block), diffusers layout
    reference/           image_full (mode 2, scale 0.7), image_range (mode 0, scale 1.0 on the first half of the steps)
  dev3/diffusers/        the tiny FLUX.1-dev pipeline with a random 3-dual-block transformer (so that XLabs' residual index i % residuals
                         differs from diffusers' interval rule i // ceil(blocks / residuals))
  controlnet-xlabs/      XLabs-style ControlNet (input_hint_block on the control pixels, 2 dual- / 0 single-stream blocks), diffusers layout
    original/flux-tiny-controlnet.safetensors   the same weights under XLabs' original names (x-flux ControlNetFlux)
    reference/           on dev3: image_full (scale 0.7), image_range (scale 1.0, first half), image_base (dev3 without control)
  controlnet-multi/reference/
                         image_pair: FluxMultiControlNetModel([controlnet/, controlnet-union/]), control.png at 0.7 + control2.png at 0.5 (mode 1)
                         image_union2: FluxMultiControlNetModel([controlnet-union/]), control.png mode 0 at 0.6 + control2.png mode 3 at 0.8
                         (control_guidance_start / _end given per image, else diffusers runs only the first image of a one-net set)

The control latents are the VAE encoder's mean (as the engine encodes them). Requires torch, diffusers and safetensors and the tiny FLUX
pipelines (tools/make-tiny-flux.py) and tools/make-flux-controlnet-references.py's controlnet/.
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch

STEPS = 4
GUIDANCE = 3.5
HEIGHT = 64
WIDTH = 96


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


def xlabs_names(state):
    """diffusers FluxControlNetModel names (dual-stream blocks, hint block) -> XLabs' original x-flux ControlNetFlux names."""
    out = {}
    simple = {
        "x_embedder": "img_in", "context_embedder": "txt_in", "controlnet_x_embedder": "pos_embed_input",
        "time_text_embed.timestep_embedder.linear_1": "time_in.in_layer", "time_text_embed.timestep_embedder.linear_2": "time_in.out_layer",
        "time_text_embed.guidance_embedder.linear_1": "guidance_in.in_layer", "time_text_embed.guidance_embedder.linear_2": "guidance_in.out_layer",
        "time_text_embed.text_embedder.linear_1": "vector_in.in_layer", "time_text_embed.text_embedder.linear_2": "vector_in.out_layer",
        "input_hint_block.conv_in": "input_hint_block.0", "input_hint_block.conv_out": "input_hint_block.14",
    }
    for k in range(6):
        simple[f"input_hint_block.blocks.{k}"] = f"input_hint_block.{2 * k + 2}"
    block = {
        "norm1.linear": "img_mod.lin", "norm1_context.linear": "txt_mod.lin", "attn.to_out.0": "img_attn.proj", "attn.to_add_out": "txt_attn.proj",
        "ff.net.0.proj": "img_mlp.0", "ff.net.2": "img_mlp.2", "ff_context.net.0.proj": "txt_mlp.0", "ff_context.net.2": "txt_mlp.2",
    }
    norms = {"attn.norm_q": "img_attn.norm.query_norm", "attn.norm_k": "img_attn.norm.key_norm",
             "attn.norm_added_q": "txt_attn.norm.query_norm", "attn.norm_added_k": "txt_attn.norm.key_norm"}
    for name, tensor in state.items():
        module, _, suffix = name.rpartition(".")
        if module in simple:
            out[f"{simple[module]}.{suffix}"] = tensor
        elif name.startswith("controlnet_blocks."):
            out[name] = tensor
        elif name.startswith("transformer_blocks."):
            _, index, inner = name.split(".", 2)
            inner_module, _, suffix = inner.rpartition(".")
            prefix = f"double_blocks.{index}."
            if inner_module in block:
                out[prefix + block[inner_module] + "." + suffix] = tensor
            elif inner_module in norms:
                out[prefix + norms[inner_module] + ".scale"] = tensor
            elif inner_module in ("attn.to_q", "attn.add_q_proj"):
                stream = "img" if inner_module == "attn.to_q" else "txt"
                parts = ("to_q", "to_k", "to_v") if stream == "img" else ("add_q_proj", "add_k_proj", "add_v_proj")
                out[f"{prefix}{stream}_attn.qkv.{suffix}"] = torch.cat([state[f"transformer_blocks.{index}.attn.{p}.{suffix}"] for p in parts])
            elif inner_module in ("attn.to_k", "attn.to_v", "attn.add_k_proj", "attn.add_v_proj"):
                continue
            else:
                raise KeyError(name)
        else:
            raise KeyError(name)
    return {k: v.contiguous() for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.expanduser("~/models/flux/tiny-random-flux"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    from diffusers import FluxControlNetModel, FluxControlNetPipeline, FluxPipeline, FluxTransformer2DModel
    from diffusers.models.controlnets.controlnet_flux import FluxMultiControlNetModel
    from diffusers.models.autoencoders import vae as vae_module
    from safetensors.torch import save_file

    vae_module.DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean

    root = args.root
    base = FluxPipeline.from_pretrained(os.path.join(root, "dev", "diffusers"), torch_dtype=torch.float32)
    base.set_progress_bar_config(disable=True)
    c = base.transformer.config
    with open(os.path.join(root, "dev", "reference", "index.json")) as f:
        prompt = json.load(f)["prompt"]
    first, second = control_images()
    noise = torch.randn(1, 16, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(42))
    packed = FluxPipeline._pack_latents(noise, 1, 16, HEIGHT // 8, WIDTH // 8)
    kwargs = dict(height=HEIGHT, width=WIDTH, num_inference_steps=STEPS, guidance_scale=GUIDANCE, output_type="pt", max_sequence_length=512)
    common = dict(patch_size=c.patch_size, in_channels=c.in_channels, attention_head_dim=c.attention_head_dim, num_attention_heads=c.num_attention_heads,
                  joint_attention_dim=c.joint_attention_dim, pooled_projection_dim=c.pooled_projection_dim, guidance_embeds=c.guidance_embeds,
                  axes_dims_rope=c.axes_dims_rope)

    def pipeline(transformer, controlnet):
        pipe = FluxControlNetPipeline(scheduler=base.scheduler, vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer,
                                      text_encoder_2=base.text_encoder_2, tokenizer_2=base.tokenizer_2, transformer=transformer, controlnet=controlnet)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def write_inputs(ref, index):
        save_ref(ref, "noise", noise, index)
        for name, image in (("control", first), ("control2", second)):
            save_ref(ref, name, torch.from_numpy(np.array(image)).permute(2, 0, 1).to(torch.float32) / 255, index)
            image.save(os.path.join(ref, name + ".png"))

    def write_index(ref, index, runs):
        with open(os.path.join(ref, "index.json"), "w") as f:
            json.dump({"tensors": index, "prompt": prompt, "steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT, "width": WIDTH, **runs}, f, indent=1)

    # 1. Union ControlNet.
    union = FluxControlNetModel(num_layers=1, num_single_layers=1, num_mode=4, **common)
    union.load_state_dict(base.transformer.state_dict(), strict=False)
    randomize(union, 7)
    union.eval()
    union_dir = os.path.join(root, "controlnet-union")
    union.save_pretrained(union_dir, safe_serialization=True)
    pipe = pipeline(base.transformer, union)
    ref = os.path.join(union_dir, "reference")
    index = {}
    write_inputs(ref, index)
    save_ref(ref, "image_base", base(prompt=prompt, latents=packed.clone(), **kwargs).images[0], index)
    save_ref(ref, "image_full", pipe(prompt=prompt, control_image=first, control_mode=2, controlnet_conditioning_scale=0.7, latents=packed.clone(),
                                     **kwargs).images[0], index)
    save_ref(ref, "image_range", pipe(prompt=prompt, control_image=first, control_mode=0, controlnet_conditioning_scale=1.0, control_guidance_end=0.5,
                                      latents=packed.clone(), **kwargs).images[0], index)
    write_index(ref, index, {"full": {"scale": 0.7, "start": 0.0, "end": 1.0, "mode": 2}, "range": {"scale": 1.0, "start": 0.0, "end": 0.5, "mode": 0}})

    # 2. XLabs ControlNet on a 3-dual-block transformer.
    dev3 = os.path.join(root, "dev3", "diffusers")
    if os.path.exists(dev3):
        shutil.rmtree(dev3)
    shutil.copytree(os.path.join(root, "dev", "diffusers"), dev3, ignore=shutil.ignore_patterns("transformer"))
    transformer3 = FluxTransformer2DModel(num_layers=3, num_single_layers=c.num_single_layers, **common)
    transformer3.load_state_dict(base.transformer.state_dict(), strict=False)
    randomize(transformer3, 11, std=0.02)
    transformer3.eval()
    transformer3.save_pretrained(os.path.join(dev3, "transformer"), safe_serialization=True)
    base3 = FluxPipeline(scheduler=base.scheduler, vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer,
                         text_encoder_2=base.text_encoder_2, tokenizer_2=base.tokenizer_2, transformer=transformer3)
    base3.set_progress_bar_config(disable=True)
    # patch_size 2: only the hint block's packing reads it (its 16 channels at 1/8 into 64-feature tokens), as in XLabs' diffusers configs.
    xlabs = FluxControlNetModel(num_layers=2, num_single_layers=0, conditioning_embedding_channels=16, **{**common, "patch_size": 2})
    xlabs.load_state_dict(transformer3.state_dict(), strict=False)
    randomize(xlabs, 13)
    # The hint block's zero-initialised output convolution gets real weights too, so the control image matters.
    torch.manual_seed(17)
    for p in xlabs.input_hint_block.parameters():
        p.copy_(torch.randn_like(p) * 0.2)
    xlabs.eval()
    xlabs_dir = os.path.join(root, "controlnet-xlabs")
    xlabs.save_pretrained(xlabs_dir, safe_serialization=True)
    os.makedirs(os.path.join(xlabs_dir, "original"), exist_ok=True)
    save_file(xlabs_names(xlabs.state_dict()), os.path.join(xlabs_dir, "original", "flux-tiny-controlnet.safetensors"))
    pipe = pipeline(transformer3, xlabs)
    ref = os.path.join(xlabs_dir, "reference")
    index = {}
    write_inputs(ref, index)
    save_ref(ref, "image_base", base3(prompt=prompt, latents=packed.clone(), **kwargs).images[0], index)
    save_ref(ref, "image_full", pipe(prompt=prompt, control_image=first, controlnet_conditioning_scale=0.7, latents=packed.clone(), **kwargs).images[0], index)
    save_ref(ref, "image_range", pipe(prompt=prompt, control_image=first, controlnet_conditioning_scale=1.0, control_guidance_end=0.5,
                                      latents=packed.clone(), **kwargs).images[0], index)
    write_index(ref, index, {"full": {"scale": 0.7, "start": 0.0, "end": 1.0}, "range": {"scale": 1.0, "start": 0.0, "end": 0.5}})

    # 3. Multi-ControlNet: two nets (plain + union), and one union net run for two control images.
    plain = FluxControlNetModel.from_pretrained(os.path.join(root, "controlnet"), torch_dtype=torch.float32)
    ref = os.path.join(root, "controlnet-multi", "reference")
    index = {}
    write_inputs(ref, index)
    save_ref(ref, "image_base", base(prompt=prompt, latents=packed.clone(), **kwargs).images[0], index)
    pipe = pipeline(base.transformer, FluxMultiControlNetModel([plain, union]))
    save_ref(ref, "image_pair", pipe(prompt=prompt, control_image=[first, second], control_mode=[None, 1], controlnet_conditioning_scale=[0.7, 0.5],
                                     latents=packed.clone(), **kwargs).images[0], index)
    pipe = pipeline(base.transformer, FluxMultiControlNetModel([union]))
    # control_guidance_end as a list per image: with scalar start / end diffusers keeps one entry per net, and zip() then drops every image
    # after the first when one net runs several.
    save_ref(ref, "image_union2", pipe(prompt=prompt, control_image=[first, second], control_mode=[0, 3], controlnet_conditioning_scale=[0.6, 0.8],
                                       control_guidance_start=[0.0, 0.0], control_guidance_end=[1.0, 1.0], latents=packed.clone(), **kwargs).images[0], index)
    write_index(ref, index, {"pair": {"nets": ["controlnet", "controlnet-union"], "scales": [0.7, 0.5], "modes": [None, 1]},
                             "union2": {"nets": ["controlnet-union"], "scales": [0.6, 0.8], "modes": [0, 3]}})
    print("written", root)


if __name__ == "__main__":
    main()
