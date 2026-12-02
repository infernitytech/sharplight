#!/usr/bin/env python3
"""Fits latent-to-RGB preview factors for the CogVideoX VAE (#767).

Encodes images (single frames) with the CogVideoX VAE (THUDM/CogVideoX-2b's vae/, the same weights as -5b's) and fits, by least
squares over every latent pixel, the RGB of the 8 x 8 pixel block it covers (in [-1, 1]) as a linear map of the raw (unscaled) latent
channels plus a bias. Prints the [17, 3] rows (16 channel rows, then the bias) for CogVideoXFolder.RawRgbFactors; the importer divides
the channel rows by the VAE's scaling factor, since previews see model-space latents (raw x scaling factor).

usage: fit-cogvideox-latent-rgb.py VAE_FOLDER IMAGE...
Requires torch, diffusers, pillow, numpy.
"""

import sys

import numpy as np
import torch
from PIL import Image


def main():
    from diffusers import AutoencoderKLCogVideoX

    vae = AutoencoderKLCogVideoX.from_pretrained(sys.argv[1], torch_dtype=torch.float32).eval()
    xs, ys = [], []
    images = [Image.open(p).convert("RGB") for p in sys.argv[2:]]
    # Saturated colour fields widen the fit's gamut beyond natural images.
    for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 255), (0, 0, 0)]:
        images.append(Image.new("RGB", (64, 64), color))
    with torch.no_grad():
        for image in images:
            w, h = image.size
            scale = min(1.0, 384 / max(w, h))
            w, h = max(64, int(w * scale) // 8 * 8), max(64, int(h * scale) // 8 * 8)
            pixels = torch.from_numpy(np.asarray(image.resize((w, h), Image.BICUBIC), np.float32) / 127.5 - 1).permute(2, 0, 1)
            latent = vae.encode(pixels[None, :, None]).latent_dist.mean[0, :, 0]
            target = torch.nn.functional.avg_pool2d(pixels[None], 8)[0]
            xs.append(latent.reshape(latent.shape[0], -1).T.numpy())
            ys.append(target.reshape(3, -1).T.numpy())
            print(f"{w}x{h}", file=sys.stderr)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    x1 = np.concatenate([x, np.ones((x.shape[0], 1), np.float32)], axis=1)
    solution, *_ = np.linalg.lstsq(x1, y, rcond=None)
    residual = y - x1 @ solution
    print(f"rms error {np.sqrt((residual ** 2).mean()):.4f} of target rms {np.sqrt((y ** 2).mean()):.4f}", file=sys.stderr)
    for row in solution:
        print(", ".join(f"{v:.4f}f" for v in row) + ",")


if __name__ == "__main__":
    main()
