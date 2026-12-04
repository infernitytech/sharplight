#!/usr/bin/env python3
"""Creates random LoRA files for the tiny random SD 1.x, SDXL, FLUX, SD3.5, Z-Image and FLUX.2 pipelines and diffusers reference images with them loaded.

For every family a LoRA on the denoiser's attention / MLP projections (and, for SD / SDXL, the text encoders) is written in diffusers' PEFT
format and in kohya-ss' format (SD 1.x: diffusers module names with underscores; SDXL: the SGM UNet's names (input_blocks / middle_block /
output_blocks), the format kohya trains SDXL in; FLUX: Black Forest Labs names with the fused q/k/v; SD3.5: Stability's MMDiT names
with the fused q/k/v and the (shift, scale) modulation order; Z-Image: the original names with the fused qkv; FLUX.2: Black Forest Labs names). The reference images come from
diffusers' load_lora_weights (scale via cross_attention_kwargs / joint_attention_kwargs) from the same initial noise.

Written to OUT (default ~/models/lora/tiny-lora):

  {family}/peft.safetensors, {family}/kohya.safetensors     the LoRA files
  {family}/reference/{noise,image_peft,image_kohya,image_base}.f32 + index.json

Requires torch, diffusers, peft and safetensors and the tiny pipelines (tools/make-tiny-diffusion-models.py, make-tiny-sdxl.py, make-tiny-flux.py,
make-tiny-sd3.py, make-tiny-zimage.py, make-tiny-flux2.py). --families picks some of sd1 sdxl flux sd3 zimage flux2.
"""

import argparse
import json
import os
import re

import numpy as np
import torch

PROMPT = "a photograph of an astronaut riding a horse on the moon"
SCALE = 0.8
RANK = 4
ALPHA = 8.0


def save_ref(folder, name, tensor, index):
    os.makedirs(folder, exist_ok=True)
    array = tensor.detach().to(torch.float32).cpu().numpy()
    array.astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(array.shape)


def random_lora(module_shapes, generator, std=0.3):
    """module name -> (down [r, in], up [out, r]) random LoRA matrices (up not zero, unlike a fresh adapter), entries N(0, std²)."""
    out = {}
    for name, (rows, columns) in module_shapes.items():
        down = torch.randn(RANK, columns, generator=generator) * std
        up = torch.randn(rows, RANK, generator=generator) * std
        out[name] = (down, up)
    return out


def linear_shapes(model, pattern):
    return {name: tuple(m.weight.shape) for name, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.search(pattern, name)}


def peft_state(prefix, lora):
    state = {}
    for name, (down, up) in lora.items():
        state[f"{prefix}.{name}.lora_A.weight"] = down.contiguous()
        state[f"{prefix}.{name}.lora_B.weight"] = up.contiguous()
    return state


def kohya_state(prefix, lora, rename=lambda n: n):
    state = {}
    for name, (down, up) in lora.items():
        key = prefix + rename(name).replace(".", "_")
        state[key + ".lora_down.weight"] = down.contiguous()
        state[key + ".lora_up.weight"] = up.contiguous()
        state[key + ".alpha"] = torch.tensor(ALPHA)
    return state


def sgm_name(name, layers_per_block=2):
    """A diffusers SDXL UNet module name -> the SGM UNet's (inverse of diffusers' _maybe_map_sgm_blocks_to_diffusers)."""
    m = re.match(r"down_blocks\.(\d+)\.attentions\.(\d+)\.(.*)", name)
    if m:
        return f"input_blocks.{int(m[1]) * (layers_per_block + 1) + int(m[2]) + 1}.1.{m[3]}"
    m = re.match(r"up_blocks\.(\d+)\.attentions\.(\d+)\.(.*)", name)
    if m:
        return f"output_blocks.{int(m[1]) * (layers_per_block + 1) + int(m[2])}.1.{m[3]}"
    m = re.match(r"mid_block\.attentions\.0\.(.*)", name)
    if m:
        return f"middle_block.1.{m[1]}"
    raise ValueError(name)


def scale_lora(lora):
    """The LoRA as diffusers applies kohya's alpha: PEFT files carry no alpha (scale 1), so the PEFT matrices are pre-scaled."""
    return {k: (d, u * (ALPHA / RANK)) for k, (d, u) in lora.items()}


def run_sd(root, family, out):
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
    from safetensors.torch import save_file

    xl = family == "sdxl"
    pipe = (StableDiffusionXLPipeline if xl else StableDiffusionPipeline).from_pretrained(os.path.join(root, "diffusers"), torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    g = torch.Generator().manual_seed(11)
    # SDXL: std 0.15, not 0.3. With 0.3 on the UNet and both text encoders, CFG 7.5 drives the tiny UNet's latents to |x| ~ 43
    # (vs ~13 without the LoRA) where every step amplifies rounding ~100x: diffusers' own float32 image is then only ~47-50 dB from
    # its float64 one, so the reference is not reproducible across machines (#1537: 37.7 dB on fedora-ws, 61.6 on the Mac mini).
    # With 0.15 float32 and float64 agree to ~122 dB and the LoRA still moves the image to 16 dB from the unadapted one.
    std = 0.15 if xl else 0.3
    attention = r"attentions\.\d+\.transformer_blocks\.\d+\.(attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)$|attentions\.\d+\.transformer_blocks\.\d+\.ff\.net\.2$"
    unet = random_lora(linear_shapes(pipe.unet, attention), g, std)
    text = random_lora(linear_shapes(pipe.text_encoder, r"self_attn\.(q_proj|k_proj|v_proj|out_proj)$|mlp\.fc1$"), g, std)
    # diffusers recognizes a kohya text-encoder LoRA by its out_proj modules: the second encoder gets all four projections.
    text2 = random_lora(linear_shapes(pipe.text_encoder_2, r"self_attn\.(q_proj|k_proj|v_proj|out_proj)$"), g, std) if xl else {}
    folder = os.path.join(out, family)
    os.makedirs(folder, exist_ok=True)
    peft = {**peft_state("unet", scale_lora(unet)), **peft_state("text_encoder", scale_lora(text))}
    kohya = {**kohya_state("lora_unet_", unet, sgm_name if xl else (lambda n: n)), **kohya_state("lora_te1_" if xl else "lora_te_", text)}
    if xl:
        peft.update(peft_state("text_encoder_2", scale_lora(text2)))
        kohya.update(kohya_state("lora_te2_", text2))
    save_file(peft, os.path.join(folder, "peft.safetensors"))
    save_file(kohya, os.path.join(folder, "kohya.safetensors"))

    size = 64 if not xl else 64
    noise = torch.randn(1, 4, size // 8, size // 8, generator=torch.Generator().manual_seed(42))
    index = {}
    ref = os.path.join(folder, "reference")
    save_ref(ref, "noise", noise, index)
    kwargs = dict(height=size, width=size, num_inference_steps=4, guidance_scale=7.5, output_type="pt")
    save_ref(ref, "image_base", pipe(PROMPT, latents=noise.clone(), **kwargs).images[0], index)
    for name in ("peft", "kohya"):
        pipe.load_lora_weights(folder, weight_name=f"{name}.safetensors", adapter_name=name)
        pipe.set_adapters([name], adapter_weights=[SCALE])
        save_ref(ref, f"image_{name}", pipe(PROMPT, latents=noise.clone(), **kwargs).images[0], index)
        pipe.delete_adapters(name)
    with open(os.path.join(ref, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "scale": SCALE, "steps": 4, "guidance": 7.5, "size": size,
                   "scheduler": pipe.scheduler.__class__.__name__}, f, indent=1)


def fused(parts):
    """One LoRA for a fused projection from LoRAs of its row blocks: the downs stacked, the ups block-diagonal (rank = the sum)."""
    downs = [d for d, _ in parts]
    ups = [u for _, u in parts]
    up = torch.zeros(sum(u.shape[0] for u in ups), sum(d.shape[0] for d in downs))
    r = o = 0
    for d, u in parts:
        up[o:o + u.shape[0], r:r + d.shape[0]] = u
        r += d.shape[0]
        o += u.shape[0]
    return torch.cat(downs, 0), up


def swap_halves(lora):
    """diffusers' (scale, shift) modulation rows -> the original (shift, scale) order."""
    down, up = lora
    half = up.shape[0] // 2
    return down, torch.cat([up[half:], up[:half]], 0)


def put_kohya(state, key, down, up):
    state[f"{key}.lora_down.weight"] = down.contiguous()
    state[f"{key}.lora_up.weight"] = up.contiguous()
    state[f"{key}.alpha"] = torch.tensor(ALPHA * down.shape[0] / RANK)


def references(pipe, folder, noise, kwargs, extra, latents=None):
    """Writes noise, the unadapted image and one image per LoRA file (diffusers' load_lora_weights; a file diffusers cannot read takes
    the PEFT file's image, which holds the same matrices, and is noted in index.json)."""
    index = {}
    ref = os.path.join(folder, "reference")
    save_ref(ref, "noise", noise, index)
    latents = noise if latents is None else latents
    save_ref(ref, "image_base", pipe(prompt=PROMPT, latents=latents.clone(), **kwargs).images[0], index)
    images = {}
    fallback = []
    for name in ("peft", "kohya"):
        try:
            pipe.load_lora_weights(folder, weight_name=f"{name}.safetensors", adapter_name=name)
            loaded = any(name in adapters for adapters in pipe.get_list_adapters().values())
            error = None if loaded else "no module matched"
        except Exception as e:  # noqa: BLE001 - recorded in the index
            error = e
        if error is not None:
            print(f"diffusers cannot load {folder}/{name}.safetensors ({error}); its reference is the PEFT image")
            fallback.append(name)
            save_ref(ref, f"image_{name}", images["peft"], index)
            continue
        pipe.set_adapters([name], adapter_weights=[SCALE])
        images[name] = pipe(prompt=PROMPT, latents=latents.clone(), **kwargs).images[0]
        save_ref(ref, f"image_{name}", images[name], index)
        pipe.delete_adapters(name)
    with open(os.path.join(ref, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "scale": SCALE, "steps": kwargs["num_inference_steps"],
                   "guidance": kwargs["guidance_scale"], "height": kwargs["height"], "width": kwargs["width"],
                   "peft_reference_for": fallback, **extra}, f, indent=1)


def run_sd3(root, out):
    """SD3.5-shaped MMDiT (second attention, q/k norms): PEFT in diffusers names (with the text encoder and the (scale, shift)
    modulations of the last context block and norm_out), kohya in Stability's MMDiT names (fused q/k/v, (shift, scale) order)."""
    from diffusers import StableDiffusion3Pipeline
    from safetensors.torch import save_file

    pipe = StableDiffusion3Pipeline.from_pretrained(os.path.join(root, "diffusers"), torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    t = pipe.transformer
    g = torch.Generator().manual_seed(13)
    last = len(t.transformer_blocks) - 1
    pattern = (r"^transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|add_q_proj|add_k_proj|add_v_proj|to_out\.0|to_add_out)"
               r"|attn2\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.2|ff_context\.net\.2|norm1\.linear)$"
               rf"|^transformer_blocks\.{last}\.norm1_context\.linear$|^norm_out\.linear$|^context_embedder$")
    lora = random_lora(linear_shapes(t, pattern), g)
    text = random_lora(linear_shapes(pipe.text_encoder, r"self_attn\.(q_proj|k_proj|v_proj|out_proj)$"), g)
    folder = os.path.join(out, "sd3")
    os.makedirs(folder, exist_ok=True)
    save_file({**peft_state("transformer", scale_lora(lora)), **peft_state("text_encoder", scale_lora(text))},
              os.path.join(folder, "peft.safetensors"))

    kohya = kohya_state("lora_te1_", text)
    for i in range(last + 1):
        p = f"transformer_blocks.{i}."
        k = f"lora_unet_joint_blocks_{i}_"
        put_kohya(kohya, k + "x_block_attn_qkv", *fused([lora[p + f"attn.to_{x}"] for x in "qkv"]))
        put_kohya(kohya, k + "context_block_attn_qkv", *fused([lora[p + f"attn.add_{x}_proj"] for x in "qkv"]))
        put_kohya(kohya, k + "x_block_attn_proj", *lora[p + "attn.to_out.0"])
        put_kohya(kohya, k + "x_block_mlp_fc2", *lora[p + "ff.net.2"])
        put_kohya(kohya, k + "x_block_adaLN_modulation_1", *lora[p + "norm1.linear"])
        if p + "attn2.to_q" in lora:
            put_kohya(kohya, k + "x_block_attn2_qkv", *fused([lora[p + f"attn2.to_{x}"] for x in "qkv"]))
            put_kohya(kohya, k + "x_block_attn2_proj", *lora[p + "attn2.to_out.0"])
        if i < last:
            put_kohya(kohya, k + "context_block_attn_proj", *lora[p + "attn.to_add_out"])
            put_kohya(kohya, k + "context_block_mlp_fc2", *lora[p + "ff_context.net.2"])
        else:
            put_kohya(kohya, k + "context_block_adaLN_modulation_1", *swap_halves(lora[p + "norm1_context.linear"]))
    put_kohya(kohya, "lora_unet_final_layer_adaLN_modulation_1", *swap_halves(lora["norm_out.linear"]))
    put_kohya(kohya, "lora_unet_context_embedder", *lora["context_embedder"])
    save_file(kohya, os.path.join(folder, "kohya.safetensors"))

    h, w = 64, 96
    noise = torch.randn(1, 16, h // 8, w // 8, generator=torch.Generator().manual_seed(42))
    kwargs = dict(height=h, width=w, num_inference_steps=4, guidance_scale=5.0, output_type="pt", max_sequence_length=256)
    references(pipe, folder, noise, kwargs, {"length": 256})


def run_zimage(root, out):
    """Z-Image: PEFT in diffusers names (q / k / v as row blocks of the fused qkv), kohya in the original names (fused qkv)."""
    from diffusers import ZImagePipeline
    from safetensors.torch import save_file

    pipe = ZImagePipeline.from_pretrained(os.path.join(root, "diffusers"), torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    t = pipe.transformer
    g = torch.Generator().manual_seed(14)
    pattern = r"^(layers|noise_refiner|context_refiner)\.\d+\.(attention\.(to_q|to_k|to_v|to_out\.0)|feed_forward\.(w1|w2|w3)|adaLN_modulation\.0)$"
    lora = random_lora(linear_shapes(t, pattern), g)
    folder = os.path.join(out, "zimage")
    os.makedirs(folder, exist_ok=True)
    save_file(peft_state("transformer", scale_lora(lora)), os.path.join(folder, "peft.safetensors"))
    kohya = {}
    stacks = {}
    for name in lora:
        m = re.match(r"^(layers|noise_refiner|context_refiner)\.(\d+)\.", name)
        stacks.setdefault((m[1], int(m[2])), []).append(name)
    for (stack, i) in stacks:
        p = f"{stack}.{i}."
        k = f"lora_unet_{stack}_{i}_"
        put_kohya(kohya, k + "attention_qkv", *fused([lora[p + f"attention.to_{x}"] for x in "qkv"]))
        put_kohya(kohya, k + "attention_out", *lora[p + "attention.to_out.0"])
        for x in ("w1", "w2", "w3"):
            put_kohya(kohya, k + f"feed_forward_{x}", *lora[p + f"feed_forward.{x}"])
        if p + "adaLN_modulation.0" in lora:
            put_kohya(kohya, k + "adaLN_modulation_0", *lora[p + "adaLN_modulation.0"])
    save_file(kohya, os.path.join(folder, "kohya.safetensors"))

    h, w = 64, 96
    noise = torch.randn(1, 16, h // 8, w // 8, generator=torch.Generator().manual_seed(42))
    kwargs = dict(height=h, width=w, num_inference_steps=4, guidance_scale=0.0, output_type="pt", max_sequence_length=512)
    references(pipe, folder, noise, kwargs, {"length": 512})


def run_flux2(root, out):
    """FLUX.2 (Klein layout): PEFT in diffusers names (separate q / k / v, the fused single-block projections, the shared modulations,
    norm_out's (scale, shift) rows), kohya in Black Forest Labs names (fused q/k/v, (shift, scale) final modulation)."""
    from diffusers import Flux2KleinPipeline
    from safetensors.torch import save_file

    pipe = Flux2KleinPipeline.from_pretrained(os.path.join(root, "diffusers"), torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    t = pipe.transformer
    g = torch.Generator().manual_seed(15)
    pattern = (r"^transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|add_q_proj|add_k_proj|add_v_proj|to_out\.0|to_add_out)|ff\.linear_out|ff_context\.linear_out)$"
               r"|^single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out)$|^norm_out\.linear$|^double_stream_modulation_img\.linear$")
    lora = random_lora(linear_shapes(t, pattern), g)
    folder = os.path.join(out, "flux2")
    os.makedirs(folder, exist_ok=True)
    save_file(peft_state("transformer", scale_lora(lora)), os.path.join(folder, "peft.safetensors"))
    kohya = {}
    for i in range(len(t.transformer_blocks)):
        p, k = f"transformer_blocks.{i}.", f"lora_unet_double_blocks_{i}_"
        put_kohya(kohya, k + "img_attn_qkv", *fused([lora[p + f"attn.to_{x}"] for x in "qkv"]))
        put_kohya(kohya, k + "txt_attn_qkv", *fused([lora[p + f"attn.add_{x}_proj"] for x in "qkv"]))
        put_kohya(kohya, k + "img_attn_proj", *lora[p + "attn.to_out.0"])
        put_kohya(kohya, k + "txt_attn_proj", *lora[p + "attn.to_add_out"])
        put_kohya(kohya, k + "img_mlp_2", *lora[p + "ff.linear_out"])
        put_kohya(kohya, k + "txt_mlp_2", *lora[p + "ff_context.linear_out"])
    for i in range(len(t.single_transformer_blocks)):
        p, k = f"single_transformer_blocks.{i}.", f"lora_unet_single_blocks_{i}_"
        put_kohya(kohya, k + "linear1", *lora[p + "attn.to_qkv_mlp_proj"])
        put_kohya(kohya, k + "linear2", *lora[p + "attn.to_out"])
    # diffusers' kohya FLUX.2 converter drops the modulations (final_layer.adaLN_modulation.1, double_stream_modulation_*), so the kohya
    # file leaves them out to stay comparable; the PEFT file adapts them.
    save_file(kohya, os.path.join(folder, "kohya.safetensors"))

    with open(os.path.join(root, "reference", "index.json")) as f:
        tiny = json.load(f)
    h, w = tiny["height"], tiny["width"]
    noise = torch.randn(1, 16, h // 16, w // 16, generator=torch.Generator().manual_seed(42))
    kwargs = dict(height=h, width=w, num_inference_steps=tiny["steps"], guidance_scale=1.0, output_type="pt", max_sequence_length=tiny["length"])
    references(pipe, folder, noise, kwargs, {"length": tiny["length"]})


def run_flux(root, out):
    from diffusers import FluxPipeline
    from safetensors.torch import save_file

    pipe = FluxPipeline.from_pretrained(os.path.join(root, "diffusers"), torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    t = pipe.transformer
    g = torch.Generator().manual_seed(12)
    double = random_lora(linear_shapes(t, r"^transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|add_q_proj|add_k_proj|add_v_proj|to_out\.0|to_add_out)|ff\.net\.2)$"), g)
    single = random_lora(linear_shapes(t, r"^single_transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v)|proj_mlp|proj_out)$"), g)
    folder = os.path.join(out, "flux")
    os.makedirs(folder, exist_ok=True)
    save_file(peft_state("transformer", scale_lora({**double, **single})), os.path.join(folder, "peft.safetensors"))

    # kohya / BFL: one LoRA per fused projection; q, k, v as one module whose up matrix stacks the three (block-diagonal rank 3r).
    kohya = {}

    def put(key, down, up):
        kohya[f"lora_unet_{key}.lora_down.weight"] = down.contiguous()
        kohya[f"lora_unet_{key}.lora_up.weight"] = up.contiguous()
        kohya[f"lora_unet_{key}.alpha"] = torch.tensor(ALPHA * down.shape[0] / RANK)

    def fused(parts):
        downs = [d for d, _ in parts]
        ups = [u for _, u in parts]
        rank = sum(d.shape[0] for d in downs)
        up = torch.zeros(sum(u.shape[0] for u in ups), rank)
        r = o = 0
        for d, u in parts:
            up[o:o + u.shape[0], r:r + d.shape[0]] = u
            r += d.shape[0]
            o += u.shape[0]
        return torch.cat(downs, 0), up

    blocks = len(t.transformer_blocks)
    for i in range(blocks):
        p = f"transformer_blocks.{i}."
        put(f"double_blocks_{i}_img_attn_qkv", *fused([double[p + f"attn.to_{x}"] for x in "qkv"]))
        put(f"double_blocks_{i}_txt_attn_qkv", *fused([double[p + f"attn.add_{x}_proj"] for x in "qkv"]))
        put(f"double_blocks_{i}_img_attn_proj", *double[p + "attn.to_out.0"])
        put(f"double_blocks_{i}_txt_attn_proj", *double[p + "attn.to_add_out"])
        put(f"double_blocks_{i}_img_mlp_2", *double[p + "ff.net.2"])
    for i in range(len(t.single_transformer_blocks)):
        p = f"single_transformer_blocks.{i}."
        # diffusers' kohya converter splits linear1 with FLUX.1's real widths (3 x 3072 + 12288), so the tiny file leaves it out
        # (the PEFT file adapts q / k / v / proj_mlp, the row blocks of linear1).
        put(f"single_blocks_{i}_linear2", *single[p + "proj_out"])
    save_file(kohya, os.path.join(folder, "kohya.safetensors"))

    index = {}
    ref = os.path.join(folder, "reference")
    h, w = 64, 96
    noise = torch.randn(1, 16, h // 8, w // 8, generator=torch.Generator().manual_seed(42))
    save_ref(ref, "noise", noise, index)
    packed = FluxPipeline._pack_latents(noise, 1, 16, h // 8, w // 8)
    kwargs = dict(height=h, width=w, num_inference_steps=4, guidance_scale=3.5, output_type="pt", max_sequence_length=512)
    save_ref(ref, "image_base", pipe(PROMPT, latents=packed.clone(), **kwargs).images[0], index)
    for name in ("peft", "kohya"):
        pipe.load_lora_weights(folder, weight_name=f"{name}.safetensors", adapter_name=name)
        pipe.set_adapters([name], adapter_weights=[SCALE])
        save_ref(ref, f"image_{name}", pipe(PROMPT, latents=packed.clone(), **kwargs).images[0], index)
        pipe.delete_adapters(name)
    with open(os.path.join(ref, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "scale": SCALE, "steps": 4, "guidance": 3.5, "height": h, "width": w,
                   "length": 512}, f, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/lora/tiny-lora"))
    parser.add_argument("--families", nargs="+", default=["sd1", "sdxl", "flux"])
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    home = os.path.expanduser("~/models")
    for family in args.families:
        if family == "flux":
            run_flux(os.path.join(home, "flux/tiny-random-flux/dev"), args.out)
        elif family == "sd3":
            run_sd3(os.path.join(home, "sd3/tiny-random-sd3/sd35"), args.out)
        elif family == "flux2":
            run_flux2(os.path.join(home, "flux2/tiny-random-flux2"), args.out)
        elif family == "zimage":
            run_zimage(os.path.join(home, "zimage/tiny-random-zimage"), args.out)
        else:
            run_sd(os.path.join(home, "sd/tiny-random-sd" if family == "sd1" else "sd/tiny-random-sdxl"), family, args.out)
        print("written", family)


if __name__ == "__main__":
    main()
