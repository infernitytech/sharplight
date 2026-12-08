#!/usr/bin/env python3
"""Creates a tiny random MiniMax H3 audio VAE and diffusers reference outputs; with --real, references of the released file.

MiniMax H3's audio autoencoder (diffusers' AutoencoderKLMiniMaxH3Audio) is mono: a DAC-style strided encoder with Snake activations, a
causal-attention projection (pre_block) to the latent width and the posterior mean head (mean_proj); the decoder is dec_in_proj and a
BigVGAN (anti-aliased SnakeBeta AMP blocks). The two stereo channels go through it as two batch items, and the transformer's audio rows
are channel-major: all latents of the left channel, then the right. Latents are normalized per channel with latents_mean / latents_std.

Tiny model (default; the transformer's tool is tools/make-tiny-minimax-h3.py), written to OUT (default
~/models/video/tiny-random-minimax-h3/audio-vae):

  minimax_h3_audio_vae.safetensors              ComfyUI's form: weight norms folded, the resampling filters and zero_k_bias as
                                                stored buffers, latents_mean / latents_std tensors, the "minimax_h3_audio_vae" JSON
                                                metadata of the released file
  minimax_h3_audio_vae_weight_norm.safetensors  diffusers' state dict (weight_g / weight_v), same metadata
  reference/*.f32 + reference/index.json        decode: normalized latents [2, N, C] (channel-major rows) -> audio [2, N * hop];
                                                encode: audio [2, S] (S a multiple of the hop) -> normalized posterior means [2, S / hop, C]

--real FILE writes references of the released minimax_h3_audio_vae_fp32.safetensors (Comfy-Org/MiniMax-H3, vae/) to OUT (default
~/models/video/minimax-h3/audio-vae-reference): a 2 s synthetic stereo clip at 32 kHz, its normalized latents, the decode of those
latents (encode -> decode) and the decode of random N(0, 1) normalized latents.

Requires torch, diffusers >= 0.43 and safetensors.
"""

import argparse
import json
import math
import os

import numpy as np
import torch

TINY = dict(
    encoder_dim=4,
    encoder_rates=(2, 4, 5),
    latent_dim=48,
    latent_channels=4,
    num_attention_heads=8,
    decoder_dim=32,
    decoder_rates=(5, 2, 2, 2),
    decoder_kernel_sizes=(9, 4, 4, 4),
    resblock_kernel_sizes=(3, 7),
    resblock_dilation_sizes=((1, 3, 5), (1, 3, 5)),
    sampling_rate=1600,
)


class Writer:
    def __init__(self, folder):
        self.folder = folder
        self.index = {}
        os.makedirs(folder, exist_ok=True)

    def add(self, name, tensor):
        array = tensor.detach().float().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor, dtype=np.float32)
        array.astype("<f4").tofile(os.path.join(self.folder, name + ".f32"))
        self.index[name] = list(array.shape)

    def save(self, extra):
        with open(os.path.join(self.folder, "index.json"), "w") as f:
            json.dump({"tensors": self.index, **extra}, f, indent=1)


def comfy_metadata(config, mean, std):
    """The "minimax_h3_audio_vae" JSON of the released file (head count and resblock sizes are not in it)."""
    return json.dumps(
        dict(
            latents_mean=[float(v) for v in mean],
            latents_std=[float(v) for v in std],
            sample_rate=config["sampling_rate"],
            latent_channels=config["latent_channels"],
            output_channel=2,
            kwargs=dict(
                attn_proj=True,
                decoder_dim=config["decoder_dim"],
                decoder_rates=list(config["decoder_rates"]),
                decoder_type="bigvgan",
                encoder_dim=config["encoder_dim"],
                encoder_rates=list(config["encoder_rates"]),
                latent_dim=config["latent_dim"],
                sample_rate=config["sampling_rate"],
                vae_latent_channels=config["latent_channels"],
            ),
        )
    )


def folded_state(model):
    """diffusers' state dict with every weight norm folded (weight = g * v / |v|), as the released file stores it."""
    state = {}
    for name, tensor in model.state_dict().items():
        if name.endswith(".weight_g"):
            continue
        if name.endswith(".weight_v"):
            base = name[: -len("_v")]
            g = model.state_dict()[base + "_g"]
            v = tensor
            norm = v.norm(dim=tuple(range(1, v.dim())), keepdim=True)
            state[base] = (g * v / norm).contiguous()
            continue
        state[name] = tensor.contiguous()
    return state


def unfold(state):
    """The released file's folded weights as weight_g / weight_v (g = |w| over all but dim 0, v = w)."""
    result = {}
    for name, tensor in state.items():
        result[name] = tensor
    return result


def randomize(model, generator):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("weight_g"):
                parameter.copy_(0.4 + 0.6 * torch.rand(parameter.shape, generator=generator))
            elif ".alpha" in name or ".beta" in name:
                if parameter.dim() == 3:
                    # Snake1d: a positive frequency.
                    parameter.copy_(0.5 + torch.rand(parameter.shape, generator=generator))
                else:
                    # SnakeBeta: log-scale frequency and magnitude.
                    parameter.copy_(0.4 * torch.randn(parameter.shape, generator=generator))
            elif "norm" in name and name.endswith("weight"):
                parameter.copy_(1.0 + 0.1 * torch.randn(parameter.shape, generator=generator))
            else:
                fan_in = parameter[0].numel() if parameter.dim() > 1 else 1
                scale = 0.05 if parameter.dim() == 1 else 1.0 / math.sqrt(fan_in)
                parameter.copy_(scale * torch.randn(parameter.shape, generator=generator))


def denormalize(latents, mean, std):
    return latents * std.view(1, -1, 1) + mean.view(1, -1, 1)


def references(model, mean, std, out, latent_frames, samples, clip=None, seed=1):
    """Decode of normalized latents [2, N, C] and encode of a waveform [2, S]; with a clip, its encode and the decode of that."""
    generator = torch.Generator().manual_seed(seed)
    hop = model.hop_length
    writer = Writer(out)
    channels = model.config.latent_channels
    with torch.no_grad():
        latents = torch.randn(2, latent_frames, channels, generator=generator)
        audio = model.decode(denormalize(latents.transpose(1, 2), mean, std)).sample
        writer.add("decode_latent", latents)
        writer.add("decode_audio", audio[:, 0])

        if clip is None:
            t = torch.arange(samples) / samples
            clip = torch.stack([0.5 * torch.sin(2 * math.pi * 7 * t) + 0.2 * torch.randn(samples, generator=generator),
                                0.4 * torch.sin(2 * math.pi * 3 * t + 1) + 0.2 * torch.randn(samples, generator=generator)])
        assert clip.shape[-1] % hop == 0
        posterior = model.encode(clip[:, None]).latent_dist.mode()
        encoded = (posterior - mean.view(1, -1, 1)) / std.view(1, -1, 1)
        writer.add("encode_audio", clip)
        writer.add("encode_latent", encoded.transpose(1, 2))
        roundtrip = model.decode(posterior).sample
        writer.add("roundtrip_audio", roundtrip[:, 0])
    writer.save(dict(hop=hop, latent_channels=channels, sample_rate=model.config.sampling_rate))
    return audio


def tiny(out):
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(2337)
    model = AutoencoderKLMiniMaxH3Audio(**TINY).eval()
    randomize(model, generator)
    channels = TINY["latent_channels"]
    mean = 0.3 * torch.randn(channels, generator=generator)
    std = 0.8 + 0.6 * torch.rand(channels, generator=generator)
    model.register_to_config(latents_mean=mean.tolist(), latents_std=std.tolist())

    os.makedirs(out, exist_ok=True)
    metadata = {"minimax_h3_audio_vae": comfy_metadata(TINY, mean.tolist(), std.tolist())}
    folded = folded_state(model)
    folded["latents_mean"] = mean
    folded["latents_std"] = std
    save_file(folded, os.path.join(out, "minimax_h3_audio_vae.safetensors"), metadata=metadata)
    unfolded = {k: v.contiguous() for k, v in model.state_dict().items()}
    unfolded["latents_mean"] = mean
    unfolded["latents_std"] = std
    save_file(unfolded, os.path.join(out, "minimax_h3_audio_vae_weight_norm.safetensors"), metadata=metadata)

    audio = references(model, mean, std, os.path.join(out, "reference"), latent_frames=7, samples=6 * model.hop_length)
    clamped = (audio.abs() >= 1).float().mean().item()
    print(f"tiny audio VAE: hop {model.hop_length}, decode rms {audio.pow(2).mean().sqrt():.4f}, clamped {clamped:.3f} -> {out}")


def real(path, out, seconds):
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        config = json.loads(f.metadata()["minimax_h3_audio_vae"])
        state = {name: f.get_tensor(name) for name in f.keys()}
    kwargs = config["kwargs"]
    model = AutoencoderKLMiniMaxH3Audio(
        encoder_dim=kwargs["encoder_dim"],
        encoder_rates=tuple(kwargs["encoder_rates"]),
        latent_dim=kwargs["latent_dim"],
        latent_channels=config["latent_channels"],
        decoder_dim=kwargs["decoder_dim"],
        decoder_rates=tuple(kwargs["decoder_rates"]),
        sampling_rate=config["sample_rate"],
        latents_mean=config["latents_mean"],
        latents_std=config["latents_std"],
    ).eval()
    mean = state.pop("latents_mean")
    std = state.pop("latents_std")
    # The released file stores the folded weights: as weight_g = |w| (over all but dim 0) and weight_v = w they are the same weights.
    expected = model.state_dict()
    loaded = {}
    for name, tensor in state.items():
        if name + "_g" in expected:
            loaded[name + "_g"] = tensor.norm(dim=tuple(range(1, tensor.dim())), keepdim=True)
            loaded[name + "_v"] = tensor
        else:
            loaded[name] = tensor
    missing, unexpected = model.load_state_dict(loaded, strict=False)
    assert not unexpected, unexpected
    assert all(name.endswith("filter") or name.endswith("zero_k_bias") for name in missing), missing

    rate = config["sample_rate"]
    samples = int(seconds * rate)
    t = torch.arange(samples, dtype=torch.float64) / rate
    envelope = torch.clamp(t * 8, max=1.0) * torch.exp(-0.4 * t)
    chord = sum(torch.sin(2 * math.pi * f * t) / (i + 1) for i, f in enumerate((220.0, 277.18, 329.63, 440.0)))
    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(2, samples, generator=generator, dtype=torch.float64)
    left = 0.25 * envelope * chord + 0.02 * noise[0]
    right = 0.25 * envelope * torch.sin(2 * math.pi * 330.0 * t + 0.5 * torch.sin(2 * math.pi * 5 * t)) + 0.02 * noise[1]
    clip = torch.stack([left, right]).float()
    latent_frames = samples // model.hop_length
    references(model, mean, std, out, latent_frames=latent_frames, samples=samples, clip=clip, seed=11)
    print(f"real audio VAE references ({seconds} s, {latent_frames} latents per channel) -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out")
    parser.add_argument("--real", help="minimax_h3_audio_vae_fp32.safetensors: write references of the released file instead")
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    torch.manual_seed(0)
    if args.real:
        real(args.real, args.out or os.path.expanduser("~/models/video/minimax-h3/audio-vae-reference"), args.seconds)
    else:
        tiny(args.out or os.path.expanduser("~/models/video/tiny-random-minimax-h3/audio-vae"))


if __name__ == "__main__":
    main()
