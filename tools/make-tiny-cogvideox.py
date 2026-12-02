#!/usr/bin/env python3
"""Creates tiny random CogVideoX-shaped pipelines and diffusers reference outputs for the video-generation tests.

Two variants with very small widths:

  2b  CogVideoX 2B layout: sinusoidal 3-D positions added to the patch embeddings, CogVideoXDDIMScheduler with snr_shift_scale 3
  5b  CogVideoX 5B layout: 3-D RoPE on the video rows (crop region of the base grid), snr_shift_scale 1, VAE scaling factor 0.7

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


def build_models(variant):
    from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
    from transformers import T5Config, T5EncoderModel

    rotary = variant == "5b"
    torch.manual_seed(5 if rotary else 4)
    transformer = CogVideoXTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4, time_embed_dim=16, text_embed_dim=32, num_layers=2,
        sample_width=8, sample_height=6, sample_frames=13, patch_size=2, temporal_compression_ratio=4, max_text_seq_length=MAX_SEQUENCE,
        use_rotary_positional_embeddings=rotary)
    vae = AutoencoderKLCogVideoX(
        in_channels=3, out_channels=3, block_out_channels=(8, 16, 16, 32), latent_channels=4, layers_per_block=1, norm_num_groups=4,
        temporal_compression_ratio=4, sample_height=48, sample_width=64, scaling_factor=0.7 if rotary else 1.15258426)
    text = T5EncoderModel(T5Config(
        vocab_size=32128, d_model=32, d_kv=4, d_ff=64, num_layers=2, num_heads=8, feed_forward_proj="gated-gelu",
        relative_attention_num_buckets=32, relative_attention_max_distance=128, dense_act_fn="gelu_new", is_gated_act=True))
    with torch.no_grad():
        for model in (transformer, vae, text):
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
    return transformer.eval(), vae.eval(), text.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-cogvideox"))
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/video/CogVideoX-2b/tokenizer"))
    parser.add_argument("--variant", choices=["2b", "5b"], default="2b")
    args = parser.parse_args()
    out = os.path.join(args.out, args.variant)
    torch.set_grad_enabled(False)

    from diffusers import CogVideoXDDIMScheduler, CogVideoXPipeline
    from transformers import T5Tokenizer

    transformer, vae, text = build_models(args.variant)
    tokenizer = T5Tokenizer.from_pretrained(args.tokenizer)
    scheduler = CogVideoXDDIMScheduler(
        beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085, clip_sample=False, num_train_timesteps=1000,
        prediction_type="v_prediction", rescale_betas_zero_snr=True, set_alpha_to_one=True,
        snr_shift_scale=1.0 if args.variant == "5b" else 3.0, steps_offset=0, timestep_spacing="trailing")
    pipe = CogVideoXPipeline(tokenizer=tokenizer, text_encoder=text, vae=vae, transformer=transformer, scheduler=scheduler)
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

    z = transformer.config.in_channels
    latent_frames = (FRAMES - 1) // 4 + 1
    lh, lw = HEIGHT // 8, WIDTH // 8
    g = torch.Generator().manual_seed(12)
    latent = torch.randn(z, latent_frames, lh, lw, generator=g)
    context = torch.randn(1, MAX_SEQUENCE, 32, generator=g)
    rotary = pipe._prepare_rotary_positional_embeddings(HEIGHT, WIDTH, latent_frames, torch.device("cpu")) \
        if transformer.config.use_rotary_positional_embeddings else None
    out_latent = transformer(latent.permute(1, 0, 2, 3)[None], context, torch.tensor([700]), image_rotary_emb=rotary, return_dict=False)[0]
    ref.add("transformer_latent", latent)
    ref.add("transformer_timestep", torch.tensor([700.0]))
    ref.add("transformer_context", context[0])
    ref.add("transformer_out", out_latent[0].permute(1, 0, 2, 3))

    # Odd (first batch of 3, then 2) and even (2 + 2) latent frame counts.
    for name, frames in (("vae", latent_frames), ("vae_even", latent_frames - 1)):
        vae_latent = torch.randn(z, frames, lh, lw, generator=g)
        ref.add(f"{name}_latent", vae_latent)
        decoded = vae.decode(vae_latent[None] / vae.config.scaling_factor, return_dict=False)[0][0]
        ref.add(f"{name}_decoded", (decoded / 2 + 0.5).clamp(0, 1).permute(1, 0, 2, 3))

    noise = torch.randn(z, latent_frames, lh, lw, generator=g)
    ref.add("noise", noise)
    video = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, height=HEIGHT, width=WIDTH, num_frames=FRAMES, num_inference_steps=STEPS,
                 guidance_scale=GUIDANCE, latents=noise.permute(1, 0, 2, 3)[None].clone(), output_type="np",
                 max_sequence_length=MAX_SEQUENCE).frames[0]
    ref.add("video", torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2))
    ref.save(extra)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
