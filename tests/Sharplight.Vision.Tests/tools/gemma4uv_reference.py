"""Float64 reference of the encoder-free Gemma 4 unified tower (mmproj projector type gemma4uv, issue #867) on the mmproj's own weights.

Follows llama.cpp's clip_graph_gemma4uv (tools/mtmd/models/gemma4uv.cpp): 48x48 patches (patch_size times the pooling kernel 3) of the pixels
in [0, 1] (the file's mean 0 / std 1), flattened (channel, row, column) as ggml's im2col does, LayerNorm v.patch_norm.1 (eps 1e-5) ->
v.patch_embd (+ bias) -> LayerNorm v.patch_norm.2 -> + x table[column] + y table[row] (v.position_embd) -> LayerNorm v.patch_norm.3 ->
weightless RMS norm (eps 1e-6) -> mm.input_projection. The image must already have sides that are multiples of 48 (no resize here).

Usage: python gemma4uv_reference.py <mmproj.gguf> <image.png> <out.bin>
Writes int32 rows, int32 width, then rows x width float32 (the layout of mtmd_image_embeddings.c). Needs numpy, pillow and the gguf package.
"""
import struct
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from PIL import Image


def tensors(path):
    r = GGUFReader(path)
    out = {}
    for t in r.tensors:
        shape = [int(s) for s in reversed(t.shape)]  # outermost first
        out[t.name] = dequantize(t.data, t.tensor_type).astype(np.float64).reshape(shape)
    eps = 1e-6
    for f in r.fields.values():
        if f.name == "clip.vision.attention.layer_norm_epsilon":
            eps = float(f.parts[f.data[0]][0])
    return out, eps


def layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def main():
    w, eps = tensors(sys.argv[1])
    img = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.float64) / 255.0  # [H, W, 3]
    p = 48
    h, wd = img.shape[0] // p, img.shape[1] // p
    assert img.shape[0] == h * p and img.shape[1] == wd * p, "sides must be multiples of 48"
    # [rows, cols, C, ky, kx] -> one row per patch in raster order, features (channel, row, column).
    patches = img.reshape(h, p, wd, p, 3).transpose(0, 2, 4, 1, 3).reshape(h * wd, 3 * p * p)
    x = layer_norm(patches, w["v.patch_norm.1.weight"], w["v.patch_norm.1.bias"])
    x = x @ w["v.patch_embd.weight"].T + w["v.patch_embd.bias"]
    x = layer_norm(x, w["v.patch_norm.2.weight"], w["v.patch_norm.2.bias"])
    table = w["v.position_embd.weight"]  # [2, 1120, hidden]: x (columns) then y (rows)
    cols = np.arange(h * wd) % wd
    rows = np.arange(h * wd) // wd
    x = x + table[0][cols] + table[1][rows]
    x = layer_norm(x, w["v.patch_norm.3.weight"], w["v.patch_norm.3.bias"])
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    y = x @ w["mm.input_projection.weight"].T
    with open(sys.argv[3], "wb") as f:
        f.write(struct.pack("<ii", y.shape[0], y.shape[1]))
        f.write(y.astype("<f4").tobytes())
    print(f"{y.shape[0]} rows x {y.shape[1]}, eps {eps}")


if __name__ == "__main__":
    main()
