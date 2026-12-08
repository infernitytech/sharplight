#!/usr/bin/env python3
"""Creates a tiny random MiniMax H3 video VAE and diffusers reference outputs for the video-generation tests.

The MiniMax H3 video VAE (diffusers AutoencoderKLMiniMaxH3) has a causal 3-D CNN encoder (reflect-padded convolutions, group norms
per frame, 16x spatial and 4x temporal compression; every 17-frame clip is encoded on its own, then the last 3 latent frames of the
video are dropped: 17n + 5 frames <-> 5n + 2 latent frames) and a non-causal ViT decoder (one token per latent voxel plus register
tokens, 3-axis rotary positions, every token expanded into a 4x16x16 pixel block) that decodes 7 latent frames at a time and
cross-fades the overlapping frames. Encoding and decoding are spatially tiled (256-pixel tiles, overlaps of at least 64 pixels,
linear blends) by default.

Written to OUT/video_vae (OUT default ~/models/video/tiny-random-minimax-h3):

  minimax_h3_video_vae.safetensors   the original names of Comfy-Org's minimax_h3_video_vae_fp16.safetensors (fused per-head
                                     interleaved to_qkv, ff.w1 = [gate; value], x_embedder, encoder.down.{i}.block.{j}), with the
                                     header metadata entry "minimax_h3_video_vae" (latents_mean / latents_std, clip length, token drop,
                                     the source_config keys the shapes do not tell); f32
  diffusers/                         the same weights as a diffusers vae folder (config.json + diffusion_pytorch_model.safetensors)
  reference/*.f32                    raw little-endian f32 tensors described by reference/index.json

Reference cases (index.json "cases"): decode cases take latents in the transformer's normalized space ([C, T, h, w]) and give the
pipeline's frames [F, 3, H, W] in [0, 1] (latents * std + mean, decode, ImageNet un-normalization, clamp); encode cases take frames
[3, F, H, W] in [0, 1] and give the posterior moments [2C, T, h, w] (mean, then log-variance) and the pipeline's conditioning latents
(encode_vae_condition: sampled under seed 42, rounded to f16, normalized) with the noise the sample drew. "tile" / "overlap" are the
spatial tile size and minimum overlap in pixels (0: untiled, i.e. tiles larger than the frame).

With --real VAE_FOLDER (the diffusers vae folder of MiniMaxAI/MiniMax-H3, f32) the tool instead writes references of the released VAE
into --real-out (default ~/models/video/minimax-h3-vae/reference) for REAL_CASES with the released tiling (256 / 64): the tests compare
the engine on Comfy-Org's minimax_h3_video_vae_fp16.safetensors (beside that folder) with them.

Requires torch, diffusers >= 0.43 (AutoencoderKLMiniMaxH3) and safetensors.
"""

import argparse
import json
import os

import numpy as np
import torch

LATENT = 4
CONFIG = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=LATENT,
    block_out_channels=(32, 32, 32, 64, 64, 64),
    layers_per_block=2,
    spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
    temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
    norm_num_groups=32,
    norm_eps=1e-6,
    spatial_padding_mode="reflect",
    decoder_num_layers=2,
    decoder_num_attention_heads=2,
    decoder_attention_head_dim=24,
    decoder_num_register_tokens=4,
    decoder_ffn_mult=2,
    decoder_rope_theta=100.0,
    decoder_rope_dim_ratio=0.75,
    decoder_norm_eps=1e-5,
    clip_length=17,
    token_drop=3,
)
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
ENCODE_SEED = 42

# name -> (kind, frames or latent frames, height, width in pixels, tile, overlap)
CASES = {
    "decode": ("decode", 7, 64, 96, 0, 0),
    "decode_tiled": ("decode", 9, 96, 112, 64, 16),
    "encode_image": ("encode", 1, 64, 96, 0, 0),
    "encode_image_tiled": ("encode", 1, 96, 112, 64, 16),
    "encode_video": ("encode", 22, 64, 96, 0, 0),
    "encode_video_tiled": ("encode", 26, 96, 112, 64, 16),
}

# The released VAE (default tiling 256 / 64): a tiled decode (2 x 2 tiles), an untiled clip encode, a tiled frame encode.
REAL_CASES = {
    "decode": ("decode", 7, 320, 320, 256, 64),
    "encode_video": ("encode", 22, 64, 96, 256, 64),
    "encode_image": ("encode", 1, 320, 320, 256, 64),
}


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


def original_state(model):
    """diffusers names -> the original names of the released single file."""
    heads = model.config.decoder_num_attention_heads
    head_dim = model.config.decoder_attention_head_dim
    state = {}
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().clone().contiguous()
        if name.startswith("encoder.down_blocks."):
            parts = name.split(".")
            level = parts[2]
            if parts[3] == "resnets":
                rest = ".".join(parts[5:]).replace("conv_shortcut", "nin_shortcut")
                state[f"encoder.down.{level}.block.{parts[4]}.{rest}"] = tensor
            else:
                state[f"encoder.down.{level}.downsample.{'.'.join(parts[5:])}"] = tensor
            continue
        if name.startswith("decoder.proj_in."):
            state[name.replace("decoder.proj_in.", "decoder.x_embedder.")] = tensor
            continue
        if ".attn.to_q." in name:
            # Per head [q; k; v] (the original attention views to_qkv as [rows, heads, 3 * head_dim] and chunks the last axis).
            parts = [model.state_dict()[name.replace(".to_q.", f".to_{x}.")] for x in "qkv"]
            stacked = torch.cat([p.reshape(heads, head_dim, *p.shape[1:]) for p in parts], dim=1)
            state[name.replace(".to_q.", ".to_qkv.")] = stacked.reshape(3 * heads * head_dim, *parts[0].shape[1:]).contiguous()
            continue
        if ".attn.to_k." in name or ".attn.to_v." in name:
            continue
        if ".attn.to_out.0." in name:
            state[name.replace(".to_out.0.", ".to_out.")] = tensor
            continue
        if ".ff.net.0.proj." in name:
            value, gate = tensor.chunk(2, dim=0)
            state[name.replace(".ff.net.0.proj.", ".ff.w1.")] = torch.cat([gate, value]).contiguous()
            continue
        if ".ff.net.2." in name:
            state[name.replace(".ff.net.2.", ".ff.w2.")] = tensor
            continue
        state[name] = tensor
    dim = heads * head_dim
    state["decoder.mask_token"] = torch.zeros(1, 1, dim)
    state["latents_mean"] = torch.tensor(model.config.latents_mean, dtype=torch.float32)
    state["latents_std"] = torch.tensor(model.config.latents_std, dtype=torch.float32)
    return state


def randomize(model, generator):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".weight") and parameter.ndim >= 2:
                fan_in = parameter[0].numel()
                parameter.copy_(torch.randn(parameter.shape, generator=generator) / fan_in ** 0.5)
            elif "norm" in name and name.endswith(".weight"):
                parameter.copy_(1.0 + 0.1 * torch.randn(parameter.shape, generator=generator))
            elif name.endswith("scale1") or name.endswith("scale2"):
                parameter.copy_(0.5 + 0.2 * torch.randn(parameter.shape, generator=generator))
            else:
                parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))


def configure_tiling(model, tile, overlap):
    if tile == 0:
        model.enable_tiling(1 << 20, 1 << 20, 64, 64)
    else:
        model.enable_tiling(tile, tile, overlap, overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-minimax-h3"))
    parser.add_argument("--real", help="diffusers vae folder of the released model: write its references instead")
    parser.add_argument("--real-out", default=os.path.expanduser("~/models/video/minimax-h3-vae/reference"))
    args = parser.parse_args()

    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(2336)
    if args.real:
        torch.set_num_threads(os.cpu_count())
        model = AutoencoderKLMiniMaxH3.from_pretrained(args.real, torch_dtype=torch.float32).eval()
        run_cases(model, REAL_CASES, Reference(args.real_out), generator, list(model.config.latents_mean), list(model.config.latents_std))
        print(f"wrote {args.real_out}")
        return

    mean = (0.5 * torch.randn(LATENT, generator=generator)).tolist()
    std = (0.5 + torch.rand(LATENT, generator=generator)).tolist()
    model = AutoencoderKLMiniMaxH3(**CONFIG, latents_mean=tuple(mean), latents_std=tuple(std)).eval()
    randomize(model, generator)

    root = os.path.join(args.out, "video_vae")
    os.makedirs(root, exist_ok=True)
    metadata = {
        "minimax_h3_video_vae": json.dumps({
            "latents_mean": mean,
            "latents_std": std,
            "vae_clip_length": CONFIG["clip_length"],
            "vae_token_drop": CONFIG["token_drop"],
            # The keys of the released file's source_config that shapes do not tell.
            "source_config": {
                "space_down": list(CONFIG["spatial_downsample_factors"]),
                "time_down": list(CONFIG["temporal_downsample_factors"]),
                "padding_mode": "reflect",
                "pixel_norm_type": "imagenet",
                "vit_decoder_kwargs": {
                    "dim_head": CONFIG["decoder_attention_head_dim"],
                    "heads": CONFIG["decoder_num_attention_heads"],
                    "num_layers": CONFIG["decoder_num_layers"],
                    "rope_dim_ratio": CONFIG["decoder_rope_dim_ratio"],
                    "rope_theta": CONFIG["decoder_rope_theta"],
                },
            },
        })
    }
    save_file(original_state(model), os.path.join(root, "minimax_h3_video_vae.safetensors"), metadata=metadata)
    model.save_pretrained(os.path.join(root, "diffusers"), safe_serialization=True)

    run_cases(model, CASES, Reference(os.path.join(root, "reference")), generator, mean, std)
    print(f"wrote {root}")


def run_cases(model, cases_spec, reference, generator, mean, std):
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from diffusers.utils.torch_utils import randn_tensor

    latent_channels = model.config.latent_channels
    latents_mean = torch.tensor(mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(std).view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    cases = {}
    with torch.no_grad():
        for name, (kind, frames, height, width, tile, overlap) in cases_spec.items():
            configure_tiling(model, tile, overlap)
            cases[name] = dict(kind=kind, frames=frames, height=height, width=width, tile=tile, overlap=overlap)
            if kind == "decode":
                latents = torch.randn(1, latent_channels, frames, height // 16, width // 16, generator=generator)
                video = model.decode(latents * latents_std + latents_mean, return_dict=False)[0]
                video = (video * pixel_std + pixel_mean).clamp(0, 1)
                reference.add(f"{name}_latent", latents[0])
                reference.add(f"{name}_frames", video[0].permute(1, 0, 2, 3))
                cases[name]["pixel_frames"] = video.shape[2]
                continue

            # Smooth random frames in [0, 1], quantized to 8 bits like the pipeline's uint8 pixels.
            coarse = torch.rand(1, 3, frames, height // 8, width // 8, generator=generator)
            pixels = torch.nn.functional.interpolate(coarse, size=(frames, height, width), mode="trilinear", align_corners=False)
            pixels = (pixels * 255).round().clamp(0, 255)
            reference.add(f"{name}_pixels", pixels[0] / 255.0)
            normalized = (pixels / 255.0 - pixel_mean) / pixel_std
            posterior = model.encode(normalized, return_dict=False)[0]
            reference.add(f"{name}_moments", posterior.parameters[0])
            noise = randn_tensor(posterior.mean.shape, generator=torch.Generator().manual_seed(ENCODE_SEED), dtype=posterior.mean.dtype)
            reference.add(f"{name}_noise", noise[0])
            condition = encode_vae_condition(model, pixels.to(torch.uint8), PIXEL_MEAN, PIXEL_STD, ENCODE_SEED)
            reference.add(f"{name}_condition", condition[0])
            sampled = (posterior.mean + posterior.std * noise).to(torch.float16).float()
            torch.testing.assert_close((sampled - latents_mean) / latents_std, condition, rtol=0, atol=0)
            cases[name]["latent_frames"] = posterior.mean.shape[2]

    reference.save(dict(
        config={k: list(v) if isinstance(v, tuple) else v for k, v in model.config.items() if not k.startswith("_")},
        latents_mean=mean,
        latents_std=std,
        pixel_mean=PIXEL_MEAN,
        pixel_std=PIXEL_STD,
        cases=cases,
    ))


if __name__ == "__main__":
    main()
