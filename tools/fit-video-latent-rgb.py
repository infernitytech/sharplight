#!/usr/bin/env python3
"""Evaluates and fits latent-to-RGB preview factors of the video VAEs (Wan 2.1 / 2.2, HunyuanVideo, LTX-Video; #1010).

Encodes each image as a static clip of 1 + 2 t frames (t = the VAE's temporal factor, so three latent frames: the causal first one,
which sees one frame, and two that see t frames each) with the diffusers VAE, moves the latents into the model space the sampler
steps on (the diffusers pipelines' normalization, which is ComfyUI's process_in: Wan (x - mean) / std, HunyuanVideo x * scaling_factor,
LTX (x - mean) * scaling_factor / std), and compares the RGB of the s x s pixel block every latent pixel covers (in [-1, 1]) with
latents @ factors + bias:

  * for the given factor table (--factors: the C# array body of VideoLatentRgbFactors, i.e. C + 1 rows of three floats) it prints the
    RMS error and per-channel mean error on the first latent frame and on the later ones;
  * it fits a new table by least squares over every latent pixel of every latent frame (the later frames weighted as they occur in a
    video of --video-latent-frames latent frames) and prints its rows in the same format, with the same errors.

usage: fit-video-latent-rgb.py FAMILY VAE_FOLDER IMAGE_DIR [--factors FILE] [--images N] [--size S]
FAMILY: wan, hunyuan, ltx. Requires torch, diffusers, pillow, numpy.
"""

import argparse
import glob
import os
import random
import re
import sys

import numpy as np
import torch
from PIL import Image


def load_vae(family, folder):
    import diffusers

    cls = {"wan": diffusers.AutoencoderKLWan, "hunyuan": diffusers.AutoencoderKLHunyuanVideo, "ltx": diffusers.AutoencoderKLLTXVideo}[family]
    vae = cls.from_pretrained(folder, torch_dtype=torch.float32).cuda().eval()
    cfg = vae.config
    if family == "wan":
        spatial = 16 if getattr(cfg, "patch_size", None) else 8
        mean = torch.tensor(cfg.latents_mean).view(1, -1, 1, 1, 1).cuda()
        std = torch.tensor(cfg.latents_std).view(1, -1, 1, 1, 1).cuda()
        return vae, spatial, 4, lambda x: (x - mean) / std
    if family == "hunyuan":
        return vae, 8, 4, lambda x: x * cfg.scaling_factor
    mean = vae.latents_mean.view(1, -1, 1, 1, 1).cuda()
    std = vae.latents_std.view(1, -1, 1, 1, 1).cuda()
    return vae, vae.spatial_compression_ratio, vae.temporal_compression_ratio, lambda x: (x - mean) * cfg.scaling_factor / std


def read_factors(path):
    values = [float(v) for v in re.findall(r"-?\d+\.\d+(?:[eE]-?\d+)?", open(path).read())]
    return np.array(values, np.float64).reshape(-1, 3)


def errors(x, y, table):
    x1 = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    residual = np.clip(x1 @ table, -1, 1) - y
    # In 0..255 units: [-1, 1] spans 255.
    return np.sqrt((residual ** 2).mean()) * 127.5, np.abs(residual.mean(axis=0)).max() * 127.5, 20 * np.log10(2 / max(np.sqrt((residual ** 2).mean()), 1e-9))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["wan", "hunyuan", "ltx"])
    parser.add_argument("vae")
    parser.add_argument("images")
    parser.add_argument("--factors")
    parser.add_argument("--images-count", type=int, default=96)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--video-latent-frames", type=int, default=21)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    vae, spatial, temporal, normalize = load_vae(args.family, args.vae)
    files = sorted(glob.glob(os.path.join(args.images, "**", "*.*"), recursive=True))
    files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.Random(args.seed).shuffle(files)
    images = [Image.open(p).convert("RGB") for p in files[: args.images_count]]
    # Saturated colour fields widen the fit's gamut beyond natural images (as tools/fit-cogvideox-latent-rgb.py).
    for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 255), (0, 0, 0)]:
        images.append(Image.new("RGB", (args.size, args.size), color))

    def encode(batch):
        first_x, first_y, rest_x, rest_y = [], [], [], []
        frames = 1 + 2 * temporal
        with torch.no_grad():
            for image in batch:
                w, h = image.size
                scale = args.size / min(w, h)
                w, h = int(w * scale) // spatial * spatial, int(h * scale) // spatial * spatial
                pixels = torch.from_numpy(np.asarray(image.resize((w, h), Image.BICUBIC), np.float32) / 127.5 - 1).permute(2, 0, 1).cuda()
                clip = pixels[None, :, None].expand(1, 3, frames, h, w).contiguous()
                latent = normalize(vae.encode(clip).latent_dist.mean)[0]  # [C, 3, h / s, w / s]
                target = torch.nn.functional.avg_pool2d(pixels[None], spatial)[0].reshape(3, -1).T.double().cpu().numpy()
                for t in range(latent.shape[1]):
                    x = latent[:, t].reshape(latent.shape[0], -1).T.double().cpu().numpy()
                    (first_x if t == 0 else rest_x).append(x)
                    (first_y if t == 0 else rest_y).append(target)
        return np.concatenate(first_x), np.concatenate(first_y), np.concatenate(rest_x), np.concatenate(rest_y)

    train = encode(images)
    held_out = encode([Image.open(p).convert("RGB") for p in files[args.images_count: 2 * args.images_count]])
    print(f"{len(images)} training images (incl. 8 colour fields), {args.images_count} held-out images, latent channels {train[0].shape[1]}, "
          f"spatial {spatial}, temporal {temporal}", file=sys.stderr)

    def report(name, first_table, rest_table=None):
        rest_table = first_table if rest_table is None else rest_table
        for label, (fx, fy, rx, ry) in [("training", train), ("held-out", held_out)]:
            rms0, mean0, psnr0 = errors(fx, fy, first_table)
            rms1, mean1, psnr1 = errors(rx, ry, rest_table)
            print(f"{name} ({label}): first latent frame rms {rms0:.1f} / 255 ({psnr0:.1f} dB), worst channel-mean {mean0:.1f}; "
                  f"later frames rms {rms1:.1f} ({psnr1:.1f} dB), worst channel-mean {mean1:.1f}", file=sys.stderr)

    def fit(x, y):
        x1 = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        return np.linalg.lstsq(x1, y, rcond=None)[0]

    def emit(title, table):
        print(f"// {title}")
        for row in table:
            print(", ".join(f"{v:.4f}f" for v in row) + ",")

    if args.factors:
        report("given factors", read_factors(args.factors))
    first_x, first_y, rest_x, rest_y = train
    # One table for every latent frame: the later frames weighted as in a video of N latent frames (one first frame, N - 1 later ones).
    weight = np.sqrt((args.video_latent_frames - 1) * first_x.shape[0] / rest_x.shape[0])
    w = np.concatenate([np.ones(first_x.shape[0]), np.full(rest_x.shape[0], weight)])[:, None]
    x1 = np.concatenate([np.concatenate([first_x, rest_x]), np.ones((first_x.shape[0] + rest_x.shape[0], 1))], axis=1)
    one = np.linalg.lstsq(x1 * w, np.concatenate([first_y, rest_y]) * w, rcond=None)[0]
    report("one fitted table", one)
    first, rest = fit(first_x, first_y), fit(rest_x, rest_y)
    report("first / later fitted tables", first, rest)
    emit("one table for every latent frame", one)
    emit("first latent frame", first)
    emit("later latent frames", rest)


if __name__ == "__main__":
    main()
