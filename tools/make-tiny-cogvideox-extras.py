#!/usr/bin/env python3
"""Adds the #767 cases to the tiny random CogVideoX pipelines of tools/make-tiny-cogvideox.py (run that first).

For each variant folder ROOT/<variant> (default ROOT ~/models/video/tiny-random-cogvideox) it writes:

  single/cogvideox.safetensors        the transformer under diffusers' names (as Kijai's CogVideoX-comfy files)
  single/cogvideox-comfy.safetensors  ComfyUI's native names (comfy/ldm/cogvideo: blocks.N.q, time_embedding_linear_1, ...) under
                                      model.diffusion_model.
  single/cogvideox-sat.safetensors    the original SAT names (fused query_key_value, 12-way adaLN_modulations), the inverse of diffusers'
                                      convert_cogvideox_to_diffusers.py, under model.diffusion_model.
  single/cogvideox-sat-F16.gguf       the SAT names as a transformer-only GGUF (F16; the tiny widths are not Q8_0 block multiples)
                                      (these four also for the #765 variants 5b-i2v, 1.5, 1.5-i2v; the rest only for 2b / 5b)
  tiled/                              the diffusers folder with the VAE's sample size set to 96 x 80, so that diffusers' tiles are 48 x 40
                                      pixels (6 x 5 latent pixels: strides 5 / 4, blends 8 / 8 pixels; the weights are symlinks)
  reference/extras.json, *.f32        video_tiled: the 4-step text-to-video run of the base reference with enable_tiling() on the tiled
                                      folder's VAE; video_dynamic: the same run (untiled) with the original CogVideoX (SAT) dynamic
                                      guidance, 1 + s (1 - cos(pi ((n - i) / n)^5)) / 2 at step i (diffusers' use_dynamic_cfg evaluates it
                                      at the timestep t instead of i, so its own loop is not the reference).

Requires torch, diffusers, transformers, sentencepiece, safetensors and gguf (for the GGUF file).
"""

import argparse
import json
import math
import os
import shutil

import numpy as np
import torch


def to_comfy(state):
    block = {"attn1.to_q": "q", "attn1.to_k": "k", "attn1.to_v": "v", "attn1.norm_q": "norm_q", "attn1.norm_k": "norm_k",
             "attn1.to_out.0": "attn_out", "ff.net.0.proj": "ff_proj", "ff.net.2": "ff_out"}
    out = {}
    for name, tensor in state.items():
        new = name
        if name.startswith("time_embedding.linear_"):
            new = "time_embedding_linear_" + name[len("time_embedding.linear_"):]
        elif name.startswith("ofs_embedding.linear_"):
            new = "ofs_embedding_linear_" + name[len("ofs_embedding.linear_"):]
        elif name.startswith("transformer_blocks."):
            parts = name.split(".")
            module, kind = ".".join(parts[2:-1]), parts[-1]
            new = f"blocks.{parts[1]}.{block.get(module, module)}.{kind}"
        out["model.diffusion_model." + new] = tensor
    return out


def to_sat(state, layers):
    out = {}
    rename = [("norm_final.", "transformer.final_layernorm."), ("time_embedding.linear_1.", "time_embed.0."),
              ("time_embedding.linear_2.", "time_embed.2."), ("ofs_embedding.linear_1.", "ofs_embed.0."),
              ("ofs_embedding.linear_2.", "ofs_embed.2."), ("patch_embed.pos_embedding", "mixins.pos_embed.pos_embedding"),
              ("patch_embed.", "mixins.patch_embed."), ("norm_out.norm.", "mixins.final_layer.norm_final."),
              ("proj_out.", "mixins.final_layer.linear."), ("norm_out.linear.", "mixins.final_layer.adaLN_modulation.1.")]
    for name, tensor in state.items():
        if name.startswith("transformer_blocks."):
            continue
        for src, dst in rename:
            if name.startswith(src):
                out[dst + name[len(src):]] = tensor
                break
        else:
            raise ValueError(name)
    simple = {"norm1.norm": "input_layernorm", "norm2.norm": "post_attention_layernorm", "attn1.to_out.0": "attention.dense",
              "ff.net.0.proj": "mlp.dense_h_to_4h", "ff.net.2": "mlp.dense_4h_to_h"}
    for i in range(layers):
        b = f"transformer_blocks.{i}."
        for kind in ("weight", "bias"):
            for src, dst in simple.items():
                out[f"transformer.layers.{i}.{dst}.{kind}"] = state[f"{b}{src}.{kind}"]
            out[f"transformer.layers.{i}.attention.query_key_value.{kind}"] = torch.cat(
                [state[f"{b}attn1.to_{p}.{kind}"] for p in "qkv"])
            out[f"mixins.adaln_layer.query_layernorm_list.{i}.{kind}"] = state[f"{b}attn1.norm_q.{kind}"]
            out[f"mixins.adaln_layer.key_layernorm_list.{i}.{kind}"] = state[f"{b}attn1.norm_k.{kind}"]
            n1 = state[f"{b}norm1.linear.{kind}"].chunk(6)
            n2 = state[f"{b}norm2.linear.{kind}"].chunk(6)
            out[f"mixins.adaln_layer.adaLN_modulations.{i}.{kind}"] = torch.cat(n1[0:3] + n2[0:3] + n1[3:6] + n2[3:6])
    return {"model.diffusion_model." + k: v.contiguous() for k, v in out.items()}


def write_gguf(path, state):
    import gguf
    writer = gguf.GGUFWriter(path, "cogvideox")
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    for name, tensor in state.items():
        array = tensor.to(torch.float32).numpy()
        # city96's convention: 1-D tensors (biases, norms) stay f32, the rest f16.
        writer.add_tensor(name[len("model.diffusion_model."):], array if array.ndim == 1 else array.astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def run_dynamic(pipe, extra, noise):
    """CogVideoXPipeline's DDIM loop with the SAT dynamic guidance over the step index."""
    steps, guidance = extra["steps"], extra["guidance_scale"]
    prompt_embeds, negative_embeds = pipe.encode_prompt(extra["prompt"], extra["negative_prompt"], do_classifier_free_guidance=True,
                                                        max_sequence_length=extra["max_sequence_length"], device="cpu")
    embeds = torch.cat([negative_embeds, prompt_embeds])
    pipe.scheduler.set_timesteps(steps, device="cpu")
    timesteps = pipe.scheduler.timesteps
    latents = noise.permute(1, 0, 2, 3)[None].clone() * pipe.scheduler.init_noise_sigma
    rotary = pipe._prepare_rotary_positional_embeddings(extra["height"], extra["width"], latents.size(1), torch.device("cpu")) \
        if pipe.transformer.config.use_rotary_positional_embeddings else None
    for i, t in enumerate(timesteps):
        model_input = pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
        prediction = pipe.transformer(hidden_states=model_input, encoder_hidden_states=embeds, timestep=t.expand(2), image_rotary_emb=rotary,
                                      return_dict=False)[0].float()
        scale = 1 + guidance * (1 - math.cos(math.pi * ((steps - i) / steps) ** 5.0)) / 2
        uncond, cond = prediction.chunk(2)
        latents = pipe.scheduler.step(uncond + scale * (cond - uncond), t, latents, eta=0.0, return_dict=False)[0]
    video = pipe.decode_latents(latents)
    return pipe.video_processor.postprocess_video(video=video, output_type="np")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.expanduser("~/models/video/tiny-random-cogvideox"))
    parser.add_argument("--variant", choices=["2b", "5b", "5b-i2v", "1.5", "1.5-i2v"], default="2b",
                        help="the image-to-video and 1.5 variants (#765) get the single files only")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    from diffusers import CogVideoXPipeline
    from safetensors.torch import save_file

    root = os.path.join(args.root, args.variant)
    folder = os.path.join(root, "diffusers")
    ref_dir = os.path.join(root, "reference")
    with open(os.path.join(ref_dir, "index.json")) as f:
        index = json.load(f)
    noise = torch.from_numpy(np.fromfile(os.path.join(ref_dir, "noise.f32"), "<f4").reshape(index["tensors"]["noise"]))

    from diffusers import CogVideoXTransformer3DModel
    transformer = CogVideoXTransformer3DModel.from_pretrained(os.path.join(folder, "transformer"), torch_dtype=torch.float32)
    state = {k: v.to(torch.float32).contiguous() for k, v in transformer.state_dict().items()}
    single = os.path.join(root, "single")
    os.makedirs(single, exist_ok=True)
    save_file(state, os.path.join(single, "cogvideox.safetensors"))
    save_file(to_comfy(state), os.path.join(single, "cogvideox-comfy.safetensors"))
    sat = to_sat(state, transformer.config.num_layers)
    save_file(sat, os.path.join(single, "cogvideox-sat.safetensors"))
    write_gguf(os.path.join(single, "cogvideox-sat-F16.gguf"), sat)
    if args.variant not in ("2b", "5b"):
        print(f"wrote the single files into {single}")
        return

    pipe = CogVideoXPipeline.from_pretrained(folder, torch_dtype=torch.float32)

    # The tiled folder: the VAE's sample size doubled to 96 x 80, so diffusers' tiles are 48 x 40 pixels.
    tiled = os.path.join(root, "tiled")
    shutil.rmtree(tiled, ignore_errors=True)
    os.makedirs(tiled)
    for entry in os.listdir(folder):
        if entry != "vae":
            os.symlink(os.path.join("..", "diffusers", entry), os.path.join(tiled, entry))
    os.makedirs(os.path.join(tiled, "vae"))
    os.symlink(os.path.join("..", "..", "diffusers", "vae", "diffusion_pytorch_model.safetensors"),
               os.path.join(tiled, "vae", "diffusion_pytorch_model.safetensors"))
    with open(os.path.join(folder, "vae", "config.json")) as f:
        vae_config = json.load(f)
    vae_config["sample_height"], vae_config["sample_width"] = 96, 80
    with open(os.path.join(tiled, "vae", "config.json"), "w") as f:
        json.dump(vae_config, f, indent=2)

    tensors = {}

    def add(name, array):
        array = np.ascontiguousarray(array, np.float32)
        array.astype("<f4").tofile(os.path.join(ref_dir, name + ".f32"))
        tensors[name] = list(array.shape)

    common = dict(prompt=index["prompt"], negative_prompt=index["negative_prompt"], height=index["height"], width=index["width"],
                  num_frames=index["frames"], num_inference_steps=index["steps"], guidance_scale=index["guidance_scale"],
                  max_sequence_length=index["max_sequence_length"], output_type="np")
    add("video_dynamic", np.transpose(run_dynamic(pipe, index, noise), (0, 3, 1, 2)))
    tiled_pipe = CogVideoXPipeline.from_pretrained(tiled, torch_dtype=torch.float32)
    tiled_pipe.vae.enable_tiling()
    assert (tiled_pipe.vae.tile_sample_min_height, tiled_pipe.vae.tile_sample_min_width) == (48, 40)
    video = tiled_pipe(latents=noise.permute(1, 0, 2, 3)[None].clone(), **common).frames[0]
    add("video_tiled", np.transpose(video, (0, 3, 1, 2)))
    with open(os.path.join(ref_dir, "extras.json"), "w") as f:
        json.dump({"tensors": tensors, "tile_sample": [48, 40]}, f, indent=1)
    print(f"wrote the #767 cases into {root}")


if __name__ == "__main__":
    main()
