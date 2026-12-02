#!/usr/bin/env python3
"""Creates a tiny random Mochi 1-shaped pipeline and diffusers reference outputs for the video-generation tests.

MochiTransformer3DModel (2x2 patches, asymmetric video / caption widths, joint attention with learned per-head RoPE frequencies, the last
block video-only), the T5 encoder run with its key mask on 256 tokens, the attention pooling of the prompt, the causal VAE decoder
(AutoencoderKLMochi: per-frame group norms, replicate-padded causal convolutions, temporal expansions 3 / 2 / 1, the first five decoded
frames dropped) with random latent statistics, and FlowMatchEulerDiscreteScheduler with inverted sigmas on the linear-quadratic levels.

Written to OUT (default ~/models/video/tiny-random-mochi):

  diffusers/           diffusers folder (the tokenizer folder copied from --tokenizer, a bare spiece.model as in genmo's release)
  reference/*.f32      raw little-endian f32 reference tensors described by reference/index.json

The T5 tokenizer comes from --tokenizer (genmo/mochi-1-preview's tokenizer/ folder, or any T5 v1.1 sentencepiece folder).
Requires torch, diffusers, transformers, sentencepiece and safetensors.
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch

PROMPTS = ["a cat walking on grass", "A painting of a FOX, in the style of Van Gogh!! 123", ""]
PROMPT = "a red panda eating bamboo in a forest, cinematic"
NEGATIVE = ""
HEIGHT = 64
WIDTH = 96
FRAMES = 13
STEPS = 4
GUIDANCE = 4.5
MAX_SEQUENCE = 256
SIGMA = 0.3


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


def build_models():
    from diffusers import AutoencoderKLMochi, MochiTransformer3DModel
    from transformers import T5Config, T5EncoderModel

    torch.manual_seed(7)
    transformer = MochiTransformer3DModel(
        patch_size=2, num_attention_heads=2, attention_head_dim=16, num_layers=3, pooled_projection_dim=24, in_channels=12,
        text_embed_dim=32, time_embed_dim=256, max_sequence_length=MAX_SEQUENCE)
    g = torch.Generator().manual_seed(8)
    vae = AutoencoderKLMochi(
        in_channels=15, out_channels=3, encoder_block_out_channels=(32, 32, 32, 64), decoder_block_out_channels=(32, 32, 32, 64),
        latent_channels=12, layers_per_block=(1, 1, 1, 1, 1), temporal_expansions=(1, 2, 3), spatial_expansions=(2, 2, 2),
        latents_mean=tuple((torch.randn(12, generator=g) * 0.1).tolist()), latents_std=tuple((0.8 + torch.rand(12, generator=g) * 0.6).tolist()),
        scaling_factor=0.9)
    text = T5EncoderModel(T5Config(
        vocab_size=32128, d_model=32, d_kv=4, d_ff=64, num_layers=2, num_heads=8, feed_forward_proj="gated-gelu",
        relative_attention_num_buckets=32, relative_attention_max_distance=128, dense_act_fn="gelu_new", is_gated_act=True))
    with torch.no_grad():
        for model in (transformer, vae, text):
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        # Zero-initialized in diffusers; random frequencies exercise the per-head RoPE.
        transformer.pos_frequencies.copy_(torch.randn_like(transformer.pos_frequencies) * 0.5)
    return transformer.eval(), vae.eval(), text.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-mochi"))
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/video/mochi-1-preview/tokenizer"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    from diffusers import FlowMatchEulerDiscreteScheduler, MochiPipeline
    from transformers import T5Tokenizer

    transformer, vae, text = build_models()
    tokenizer = T5Tokenizer.from_pretrained(args.tokenizer)
    scheduler = FlowMatchEulerDiscreteScheduler(invert_sigmas=True, num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    pipe = MochiPipeline(tokenizer=tokenizer, text_encoder=text, vae=vae, transformer=transformer, scheduler=scheduler)
    folder = os.path.join(args.out, "diffusers")
    pipe.save_pretrained(folder, safe_serialization=True)
    shutil.rmtree(os.path.join(folder, "tokenizer"))
    shutil.copytree(args.tokenizer, os.path.join(folder, "tokenizer"))
    ref = Reference(os.path.join(args.out, "reference"))
    extra = {"height": HEIGHT, "width": WIDTH, "frames": FRAMES, "steps": STEPS, "guidance_scale": GUIDANCE, "prompt": PROMPT,
             "negative_prompt": NEGATIVE, "max_sequence_length": MAX_SEQUENCE}

    tokens = {}
    for i, prompt in enumerate(PROMPTS):
        tokens[prompt] = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        embeds, mask = pipe._get_t5_prompt_embeds(prompt, max_sequence_length=MAX_SEQUENCE, device="cpu", dtype=torch.float32)
        ref.add(f"text_hidden_{i}", embeds[0])
        ref.add(f"text_mask_{i}", mask[0].float())
    extra["tokens"] = tokens

    z = transformer.config.in_channels
    latent_frames = (FRAMES - 1) // 6 + 1
    lh, lw = HEIGHT // 8, WIDTH // 8
    g = torch.Generator().manual_seed(12)
    latent = torch.randn(z, latent_frames, lh, lw, generator=g)
    context = torch.randn(1, MAX_SEQUENCE, 32, generator=g)
    ref.add("transformer_latent", latent)
    ref.add("transformer_timestep", torch.tensor([SIGMA * 1000.0]))
    ref.add("transformer_context", context[0])
    # Mochi's timestep is (1 - sigma) * 1000 and its prediction x0 - eps: the graph takes sigma * 1000 and returns eps - x0.
    for name, valid in (("", 7), ("_empty", 0)):
        mask = torch.zeros(1, MAX_SEQUENCE, dtype=torch.bool)
        mask[0, :valid] = True
        out = transformer(latent[None], context, torch.tensor([(1 - SIGMA) * 1000.0]), mask, return_dict=False)[0]
        ref.add(f"transformer_mask{name}", mask[0].float())
        ref.add(f"transformer_out{name}", -out[0])

    vae_latent = torch.randn(z, latent_frames, lh, lw, generator=g)
    ref.add("vae_latent", vae_latent)
    mean = torch.tensor(vae.config.latents_mean).view(1, z, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, z, 1, 1, 1)
    decoded = vae.decode(vae_latent[None] * std / vae.config.scaling_factor + mean, return_dict=False)[0][0]
    ref.add("vae_decoded", (decoded / 2 + 0.5).clamp(0, 1).permute(1, 0, 2, 3))

    noise = torch.randn(z, latent_frames, lh, lw, generator=g)
    ref.add("noise", noise)
    video = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, height=HEIGHT, width=WIDTH, num_frames=FRAMES, num_inference_steps=STEPS,
                 guidance_scale=GUIDANCE, latents=noise[None].clone(), output_type="np", max_sequence_length=MAX_SEQUENCE).frames[0]
    ref.add("video", torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2))
    ref.save(extra)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
