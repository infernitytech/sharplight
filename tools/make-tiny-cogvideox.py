#!/usr/bin/env python3
"""Creates tiny random CogVideoX-shaped pipelines and diffusers reference outputs for the video-generation tests.

Variants with very small widths:

  2b       CogVideoX 2B layout: sinusoidal 3-D positions added to the patch embeddings, CogVideoXDDIMScheduler with snr_shift_scale 3
  5b       CogVideoX 5B layout: 3-D RoPE on the video rows (crop region of the base grid), snr_shift_scale 1, VAE scaling factor 0.7
  5b-i2v   CogVideoX-5b-I2V layout: 5b plus learned positions (perturbed, text rows included; the sinusoidal table at other frame
           counts), 2 x latent channels in (noisy latents + the encoded start image as latent frame 0), the VAE encoder
  1.5      CogVideoX 1.5 layout: temporal patches (patch_size_t 2: odd latent frame counts get one leading frame that is dropped
           before decoding), patch embedding as a Linear, RoPE on the integer "slice" grid, invert_scale_latents
  1.5-i2v  CogVideoX1.5-5B-I2V layout: 1.5 plus the ofs embedding and the start-image channels

Both: CogVideoXTransformer3DModel (2x2 patches, text rows first, expert AdaLN, per-head q / k LayerNorm), a T5 encoder run without a
mask on 226 tokens, the causal 3-D VAE decoder (AutoencoderKLCogVideoX, spatially normalized on the latents, decoded in batches of two
latent frames with the conv caches carried between them) and v-prediction DDIM on the zero-terminal-SNR schedule.

Written to OUT/<variant> (default OUT ~/models/video/tiny-random-cogvideox):

  diffusers/           diffusers folder (the tokenizer as a bare spiece.model, as in THUDM's releases)
  reference/*.f32      raw little-endian f32 reference tensors described by reference/index.json

The T5 tokenizer comes from --tokenizer (a T5 sentencepiece tokenizer folder, e.g. THUDM/CogVideoX-2b's tokenizer/).
Requires torch, diffusers, transformers, sentencepiece and safetensors.
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch

PROMPTS = ["a cat walking on grass", "A painting of a FOX, in the style of Van Gogh!! 123", "",
           "A panda, dressed in a small red jacket  and a tiny hat, sits on a wooden stool."]
PROMPT = "a red panda eating bamboo in a forest, cinematic"
NEGATIVE = "blurry, low quality"
HEIGHT = 64
WIDTH = 96
FRAMES = 17
STEPS = 4
GUIDANCE = 6.0
MAX_SEQUENCE = 226


class Reference:
    def __init__(self, folder):
        self.folder = folder
        self.index = {}
        os.makedirs(folder, exist_ok=True)

    def add(self, name, tensor):
        array = tensor.detach().to(torch.float32).cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor, np.float32)
        array.astype("<f4").tofile(os.path.join(self.folder, name + ".f32"))
        self.index[name] = list(array.shape)

    def save(self, extra):
        with open(os.path.join(self.folder, "index.json"), "w") as f:
            json.dump({"tensors": self.index, **extra}, f, indent=1)


VARIANTS = ["2b", "5b", "5b-i2v", "1.5", "1.5-i2v"]
SEEDS = {"2b": 4, "5b": 5, "5b-i2v": 6, "1.5": 7, "1.5-i2v": 8}


def build_models(variant):
    from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
    from transformers import T5Config, T5EncoderModel

    rotary = variant != "2b"
    i2v = variant.endswith("i2v")
    v15 = variant.startswith("1.5")
    torch.manual_seed(SEEDS[variant])
    extra = {}
    if variant == "5b-i2v":
        # Learned positions only apply at the sample size (diffusers refuses others), so the base grid is the test size.
        extra = dict(use_learned_positional_embeddings=True, sample_width=WIDTH // 8, sample_height=HEIGHT // 8, sample_frames=FRAMES)
    elif v15:
        extra = dict(patch_size_t=2, patch_bias=False, sample_width=WIDTH // 8 + 4, sample_height=HEIGHT // 8 + 2, sample_frames=FRAMES,
                     ofs_embed_dim=16 if i2v else None)
    else:
        extra = dict(sample_width=8, sample_height=6, sample_frames=13)
    transformer = CogVideoXTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=8 if i2v else 4, out_channels=4, time_embed_dim=16, text_embed_dim=32,
        num_layers=2, patch_size=2, temporal_compression_ratio=4, max_text_seq_length=MAX_SEQUENCE, use_rotary_positional_embeddings=rotary,
        **extra)
    vae = AutoencoderKLCogVideoX(
        in_channels=3, out_channels=3, block_out_channels=(8, 16, 16, 32), latent_channels=4, layers_per_block=1, norm_num_groups=4,
        temporal_compression_ratio=4, sample_height=48, sample_width=64, scaling_factor=0.7 if rotary else 1.15258426,
        **({"invert_scale_latents": True} if v15 else {}))
    text = T5EncoderModel(T5Config(
        vocab_size=32128, d_model=32, d_kv=4, d_ff=64, num_layers=2, num_heads=8, feed_forward_proj="gated-gelu",
        relative_attention_num_buckets=32, relative_attention_max_distance=128, dense_act_fn="gelu_new", is_gated_act=True))
    with torch.no_grad():
        for model in (transformer, vae, text):
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        if variant == "5b-i2v":
            table = transformer.patch_embed.pos_embedding
            table.add_(torch.randn_like(table) * 0.05)
    return transformer.eval(), vae.eval(), text.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-cogvideox"))
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/video/CogVideoX-2b/tokenizer"))
    parser.add_argument("--variant", choices=VARIANTS, default="2b")
    args = parser.parse_args()
    out = os.path.join(args.out, args.variant)
    os.makedirs(os.path.join(out, "reference"), exist_ok=True)
    torch.set_grad_enabled(False)

    from diffusers import CogVideoXDDIMScheduler, CogVideoXImageToVideoPipeline, CogVideoXPipeline
    from transformers import T5Tokenizer

    variant = args.variant
    i2v = variant.endswith("i2v")
    transformer, vae, text = build_models(variant)
    tokenizer = T5Tokenizer.from_pretrained(args.tokenizer)
    scheduler = CogVideoXDDIMScheduler(
        beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085, clip_sample=False, num_train_timesteps=1000,
        prediction_type="v_prediction", rescale_betas_zero_snr=True, set_alpha_to_one=True,
        snr_shift_scale=3.0 if variant == "2b" else 1.0, steps_offset=0, timestep_spacing="trailing")
    pipe = (CogVideoXImageToVideoPipeline if i2v else CogVideoXPipeline)(tokenizer=tokenizer, text_encoder=text, vae=vae, transformer=transformer, scheduler=scheduler)
    folder = os.path.join(out, "diffusers")
    pipe.save_pretrained(folder, safe_serialization=True)
    # The releases ship the tokenizer as a bare spiece.model (transformers 5 would save a tokenizer.json): copy the source folder.
    shutil.rmtree(os.path.join(folder, "tokenizer"))
    shutil.copytree(args.tokenizer, os.path.join(folder, "tokenizer"))
    ref = Reference(os.path.join(out, "reference"))
    extra = {"height": HEIGHT, "width": WIDTH, "frames": FRAMES, "steps": STEPS, "guidance_scale": GUIDANCE, "prompt": PROMPT,
             "negative_prompt": NEGATIVE, "max_sequence_length": MAX_SEQUENCE}

    tokens = {}
    for i, prompt in enumerate(PROMPTS):
        tokens[prompt] = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        embeds = pipe._get_t5_prompt_embeds(prompt, max_sequence_length=MAX_SEQUENCE, device="cpu", dtype=torch.float32)
        ref.add(f"text_hidden_{i}", embeds[0])
    extra["tokens"] = tokens

    z = transformer.config.out_channels
    latent_frames = (FRAMES - 1) // 4 + 1
    # CogVideoX 1.5 denoises a multiple of patch_size_t latent frames (a leading frame dropped before decoding).
    p_t = transformer.config.patch_size_t or 1
    denoise_frames = (latent_frames + p_t - 1) // p_t * p_t
    lh, lw = HEIGHT // 8, WIDTH // 8
    g = torch.Generator().manual_seed(12)
    # Drawn in this order so the 2b / 5b references stay those of #19.
    first_latent = torch.randn(transformer.config.in_channels, denoise_frames, lh, lw, generator=g)
    context = torch.randn(1, MAX_SEQUENCE, 32, generator=g)

    def transformer_reference(name, frames, latent=None):
        latent = torch.randn(transformer.config.in_channels, frames, lh, lw, generator=g) if latent is None else latent
        rotary = pipe._prepare_rotary_positional_embeddings(HEIGHT, WIDTH, frames, torch.device("cpu")) \
            if transformer.config.use_rotary_positional_embeddings else None
        ofs = torch.tensor([2.0]) if transformer.config.ofs_embed_dim else None
        out_latent = transformer(latent.permute(1, 0, 2, 3)[None], context, torch.tensor([700]), ofs=ofs, image_rotary_emb=rotary,
                                 return_dict=False)[0]
        ref.add(name + "_latent", latent)
        ref.add(name + "_out", out_latent[0].permute(1, 0, 2, 3))

    transformer_reference("transformer", denoise_frames, first_latent)
    ref.add("transformer_timestep", torch.tensor([700.0]))
    ref.add("transformer_context", context[0])
    if variant == "5b-i2v":
        # Other frame counts than the sample's take the sinusoidal table instead of the learned one.
        transformer_reference("transformer_short", latent_frames - 1)
        extra["short_frames"] = latent_frames - 1

    # Odd (first batch of 3, then 2) and even (2 + 2) latent frame counts.
    for name, frames in (("vae", latent_frames), ("vae_even", latent_frames - 1)):
        vae_latent = torch.randn(z, frames, lh, lw, generator=g)
        ref.add(f"{name}_latent", vae_latent)
        decoded = vae.decode(vae_latent[None] / vae.config.scaling_factor, return_dict=False)[0][0]
        ref.add(f"{name}_decoded", (decoded / 2 + 0.5).clamp(0, 1).permute(1, 0, 2, 3))

    image_args = {}
    if i2v:
        from PIL import Image
        from diffusers.pipelines.cogvideo import pipeline_cogvideox_image2video as i2v_module

        # A smooth random start image at the output size (no resize), written as raw RGB bytes.
        coarse = torch.rand(3, 4, 6, generator=g)
        smooth = torch.nn.functional.interpolate(coarse[None], size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)[0]
        rgb = (smooth.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        rgb.tofile(os.path.join(out, "reference", "image.rgb"))
        image = Image.fromarray(rgb)
        planes = torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1)
        # The engine conditions on the posterior mean; diffusers would sample it with the pipeline's generator.
        i2v_module.retrieve_latents = lambda output, generator=None, sample_mode="sample": output.latent_dist.mode()
        mean = vae.encode((planes * 2 - 1)[None, :, None]).latent_dist.mode()[0, :, 0]
        scale = vae.config.scaling_factor
        ref.add("image_latent", mean / scale if vae.config.invert_scale_latents else mean * scale)
        image_args = {"image": image}

    noise = torch.randn(z, denoise_frames, lh, lw, generator=g)
    ref.add("noise", noise)
    video = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, height=HEIGHT, width=WIDTH, num_frames=FRAMES, num_inference_steps=STEPS,
                 guidance_scale=GUIDANCE, latents=noise.permute(1, 0, 2, 3)[None].clone(), output_type="np",
                 max_sequence_length=MAX_SEQUENCE, **image_args).frames[0]
    ref.add("video", torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2))
    ref.save(extra)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
