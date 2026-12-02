#!/usr/bin/env python3
"""Diffusers references of a real CogVideoX pipeline (THUDM/CogVideoX-2b / -5b / -5b-I2V, CogVideoX1.5-5B / -I2V diffusers folders) for
the video-generation tests.

Runs the diffusers CogVideoXPipeline / CogVideoXImageToVideoPipeline (picked by model_index.json) in f32 on CUDA (TF32 off) with explicit
initial latents (components moved to the GPU only while they run) and writes, to OUT/reference: tokens (prompt / negative ids),
text_hidden / negative_hidden (the unmasked T5 states on 226 tokens), noise [C, T, h, w] (CogVideoX 1.5: T rounded up to whole temporal
patches), transformer_latent (the transformer input: the noise, for image-to-video with the start image's latents appended as channels),
transformer_out (one conditional evaluation at timestep 999, [C, T, h, w]), video [F, 3, H, W] in [0, 1], index.json; image-to-video also
image.rgb (the start image resized to the video size, raw RGB bytes) and image_latent [C, h, w] (the scaled posterior mean: the engine
conditions on the mean, so the pipeline's posterior sampling is replaced by the mean here too).

--tiling decodes with diffusers' spatial tiles (pipe.vae.enable_tiling(), #836): the reference of the engine's forced tiled decode
(VideoGenerationOptions.TiledDecode = true; index.json records "tiling": true). --sequential-offload streams the weights layer by layer
(enable_sequential_cpu_offload). --states REFERENCE takes the prompt states and the noise from an earlier reference folder
(OUT/reference of a run with the same settings) instead of running T5-XXL: no 19 GB f32 text encoder in host memory, so a tiled
reference of a model whose untiled reference exists costs only the transformer. --gpu-gib N places the f32 transformer with
accelerate (device_map, N GiB on the GPU, the rest of the layers on the CPU): the 5B's 22 GB on a 24 GB GPU with little host memory.

Usage: make-cogvideox-references.py MODEL_FOLDER OUT [--frames N] [--height H] [--width W] [--steps 20] [--image START.png] [--tiling]
       [--sequential-offload] [--states OTHER_OUT/reference] [--gpu-gib N]
Defaults: the transformer's sample size and frames (49 at 720x480 for 1.0, 81 at 1360x768 for 1.5). CogVideoX-5b-I2V only runs at its
sample size (learned positions). Requires torch (CUDA), diffusers, transformers, sentencepiece, pillow.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

PROMPT = ("A panda, dressed in a small red jacket and a tiny hat, sits on a wooden stool in a serene bamboo forest. "
          "The panda's fluffy paws strum a miniature acoustic guitar, producing soft, melodic tunes.")
NEGATIVE = "blurry, low quality, distorted"


def save(folder, index, name, tensor):
    array = tensor.detach().to(torch.float32).cpu().numpy()
    array.astype("<f4").tofile(os.path.join(folder, name + ".f32"))
    index[name] = list(array.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--device", default="cuda", help="torch device (cpu: a dry run on tiny pipelines)")
    parser.add_argument("--image", help="start image for image-to-video (default: a synthetic gradient)")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tiling", action="store_true", help="decode in diffusers' spatial tiles (vae.enable_tiling())")
    parser.add_argument("--sequential-offload", action="store_true", help="enable_sequential_cpu_offload (GPUs with less than ~28 GB)")
    parser.add_argument("--states", help="reuse text_hidden / negative_hidden / noise of this reference folder (no T5)")
    parser.add_argument("--gpu-gib", type=float, help="load the transformer with device_map: this many GiB on the GPU, the rest on the CPU")
    args = parser.parse_args()

    from diffusers import CogVideoXImageToVideoPipeline, CogVideoXPipeline
    from PIL import Image

    with open(os.path.join(args.model, "model_index.json")) as f:
        i2v = json.load(f)["_class_name"] == "CogVideoXImageToVideoPipeline"
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = os.path.join(args.out, "reference")
    os.makedirs(folder, exist_ok=True)
    index = {}
    extra = {}
    if args.states:
        extra["text_encoder"] = None
    if args.gpu_gib:
        from diffusers import CogVideoXTransformer3DModel

        extra["transformer"] = CogVideoXTransformer3DModel.from_pretrained(
            args.model, subfolder="transformer", torch_dtype=torch.float32, device_map="auto",
            max_memory={0: f"{args.gpu_gib}GiB", "cpu": "64GiB"})
    pipe = (CogVideoXImageToVideoPipeline if i2v else CogVideoXPipeline).from_pretrained(args.model, torch_dtype=torch.float32, **extra)
    sequential = args.device == "cuda" and args.sequential_offload
    placed = bool(args.gpu_gib)
    if sequential:
        pipe.enable_sequential_cpu_offload()
    elif args.device == "cuda" and not placed:
        pipe.enable_model_cpu_offload()
    if args.tiling:
        pipe.vae.enable_tiling()

    def to(module, device):
        # Sequential offload's hooks place every layer themselves, a device-mapped transformer stays where accelerate put it.
        return module if sequential or (placed and module is pipe.transformer) else module.to(device)

    config = pipe.transformer.config
    args.height = args.height or config.sample_height * 8
    args.width = args.width or config.sample_width * 8
    args.frames = args.frames or config.sample_frames
    tokens = {p: pipe.tokenizer(p, add_special_tokens=True)["input_ids"] for p in (PROMPT, NEGATIVE)}
    def load(name):
        with open(os.path.join(args.states, "index.json")) as f:
            shape = json.load(f)["tensors"][name]
        return torch.from_numpy(np.fromfile(os.path.join(args.states, name + ".f32"), dtype="<f4").reshape(shape))

    if args.states:
        embeds, negative = load("text_hidden")[None], load("negative_hidden")[None]
    else:
        embeds, negative = pipe.encode_prompt(PROMPT, NEGATIVE, do_classifier_free_guidance=True, max_sequence_length=226)
    save(folder, index, "text_hidden", embeds[0])
    save(folder, index, "negative_hidden", negative[0])

    z = config.out_channels
    latent_frames = (args.frames - 1) // 4 + 1
    p_t = config.patch_size_t or 1
    latent_frames = (latent_frames + p_t - 1) // p_t * p_t
    lh, lw = args.height // 8, args.width // 8
    generator = torch.Generator().manual_seed(args.seed)
    noise = load("noise") if args.states else torch.randn(z, latent_frames, lh, lw, generator=generator)
    save(folder, index, "noise", noise)

    transformer_input = noise
    image_args = {}
    if i2v:
        from diffusers.pipelines.cogvideo import pipeline_cogvideox_image2video as i2v_module

        if args.image:
            image = Image.open(args.image).convert("RGB").resize((args.width, args.height), Image.BICUBIC)
        else:
            y, x = np.mgrid[0:args.height, 0:args.width]
            image = Image.fromarray(np.stack([x * 255 // args.width, y * 255 // args.height, (x + y) * 255 // (args.width + args.height)],
                                             -1).astype(np.uint8))
        rgb = np.asarray(image, dtype=np.uint8)
        rgb.tofile(os.path.join(folder, "image.rgb"))
        i2v_module.retrieve_latents = lambda output, generator=None, sample_mode="sample": output.latent_dist.mode()
        vae = to(pipe.vae, args.device)
        planes = torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1)
        mean = vae.encode((planes * 2 - 1)[None, :, None].to(args.device)).latent_dist.mode()[0, :, 0].cpu()
        to(vae, "cpu")
        scale = vae.config.scaling_factor
        image_latent = mean / scale if vae.config.invert_scale_latents else mean * scale
        save(folder, index, "image_latent", image_latent)
        condition = torch.zeros_like(noise)
        condition[:, 0] = image_latent
        transformer_input = torch.cat([noise, condition], 0)
        image_args = {"image": image}
    save(folder, index, "transformer_latent", transformer_input)

    transformer = to(pipe.transformer, args.device)
    rotary = pipe._prepare_rotary_positional_embeddings(args.height, args.width, latent_frames, torch.device(args.device)) \
        if transformer.config.use_rotary_positional_embeddings else None
    ofs = torch.tensor([2.0]).to(args.device) if config.ofs_embed_dim else None
    out = transformer(transformer_input.permute(1, 0, 2, 3)[None].to(args.device), embeds.to(args.device), torch.tensor([999]).to(args.device), ofs=ofs,
                      image_rotary_emb=rotary, return_dict=False)[0]
    save(folder, index, "transformer_out", out[0].permute(1, 0, 2, 3))
    to(transformer, "cpu")
    del out
    if args.device == "cuda":
        torch.cuda.empty_cache()

    # The pipeline gets the states: frees the f32 T5-XXL (19 GB of host memory) before the VAE decode.
    pipe.text_encoder = None
    if args.device == "cuda":
        torch.cuda.empty_cache()
    start = time.time()
    video = pipe(prompt_embeds=embeds.to(args.device), negative_prompt_embeds=negative.to(args.device), height=args.height, width=args.width, num_frames=args.frames,
                 num_inference_steps=args.steps, guidance_scale=args.guidance, latents=noise.permute(1, 0, 2, 3)[None].clone(),
                 output_type="latent" if placed else "np", max_sequence_length=226, **image_args).frames
    if placed:
        # The device-mapped transformer stays on the GPU: decode only after it is gone (as the pipeline does: 1.5's padding frames off).
        pipe.transformer = None
        transformer = None
        torch.cuda.empty_cache()
        pipe.vae.to(args.device)
        padding = noise.shape[1] - ((args.frames - 1) // 4 + 1)
        video = pipe.video_processor.postprocess_video(video=pipe.decode_latents(video[:, padding:]), output_type="np")
    video = video[0]
    elapsed = time.time() - start
    save(folder, index, "video", torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2))
    with open(os.path.join(folder, "index.json"), "w") as f:
        json.dump({"tensors": index, "prompt": PROMPT, "negative_prompt": NEGATIVE, "tokens": tokens, "frames": args.frames,
                   "height": args.height, "width": args.width, "steps": args.steps, "guidance_scale": args.guidance, "seed": args.seed,
                   "seconds": elapsed, "transformer_timestep": 999.0,
                   "tiling": args.tiling}, f, indent=1)
    print(f"wrote {args.out} ({elapsed:.1f} s for the pipeline)")


if __name__ == "__main__":
    main()
