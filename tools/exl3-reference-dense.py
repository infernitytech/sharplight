#!/usr/bin/env python3
"""Reference weights of an ExLlamaV3 (EXL3) checkpoint, from exllamav3 itself (see docs/model-support.md).

  python tools/exl3-reference-dense.py <model-dir> <module-prefix> [<module-prefix> ...]

For every EXL3 module (X.trellis + X.suh / X.su + X.svh / X.sv, optional X.mcg / X.mul1 codebook marker) matching a prefix, builds
exllamav3's `LinearEXL3` from the stored tensors on the GPU (exllamav3 built from source against the local CUDA; the GPU is taken
from CUDA_VISIBLE_DEVICES) and writes
  X.rotated  its `get_inner_weight_tensor()` (the `reconstruct` kernel: trellis decoded through the codebook, rotated basis) [in, out]
             (layer modules only; the lm_head's would be half a GB)
  X.weight   its `get_weight_tensor()` (Hadamard 128 on both sides with suh / svh, float32 products rounded to f16), transposed to [out, in]
to <model-dir>/sharplight-reference/dense.safetensors. It also decodes the stored tensors independently in PyTorch (`decode` below:
per-tile cyclic MSB-first bit streams of 16-bit states, the 3INST / MCG / MUL1 codebooks, tensor_core_perm, Sylvester Hadamard) and
asserts that the rotated weights agree bit for bit and the dense ones up to one f16 ulp (the same float32 GPU matrix products in
both, so they agree exactly in practice), printing how many elements differ. The importer's dense weights (exact Hadamard sums)
differ from these in under 1 % of the values (Exl3ImportTests).
"""
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def tile_permutation():
    """exllamav3 tensor_core_perm: tile element (row-major 16 x 16, rows along in_features) of each trellis position."""
    perm = [0] * 256
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        for i, (r, c) in enumerate([(r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                                    (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8)]):
            perm[t * 8 + i] = r * 16 + c
    return torch.tensor(perm)


def u16_half(x):
    """The f16 values of the low 16 bits of an int64 tensor."""
    return (x & 0xFFFF).to(torch.int32).to(torch.int16).view(torch.float16)


def codebook(state, cb):
    if cb == "mul1":
        x = (state * 0x83DCD12D) & 0xFFFFFFFF
        s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24) + 0x6400
        h = u16_half(s).float()
        k_inv = torch.tensor(0x1EEE, dtype=torch.int16).view(torch.float16).float()
        k_bias = torch.tensor(0xC931 - 65536, dtype=torch.int16).view(torch.float16).float()
        return (h * k_inv + k_bias).half()  # exact in float32, so one rounding like __hfma
    x = (state * 0xCBAC1FED) & 0xFFFFFFFF if cb == "mcg" else (state * 89226354 + 64248484) & 0xFFFFFFFF
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    return (u16_half(x).float() + u16_half(x >> 16).float()).half()


def decode_rotated(trellis, cb):
    """The rotated weight W' [in, out] (f16) of a trellis [in / 16, out / 16, 16 K (+ 8)]."""
    tk, tn, w16 = trellis.shape
    bits, half = w16 // 16, w16 % 16 == 8
    words = trellis.contiguous().view(torch.int32).long() & 0xFFFFFFFF  # little-endian uint16 pairs = uint32 words
    nw = w16 // 2
    t = torch.arange(256)
    if half:
        pair = 2 * bits + 1
        end = (t >> 1) * pair + torch.where(t % 2 == 1, pair, bits)
    else:
        end = (t + 1) * bits
    end = end + nw * 32
    lo, hi = ((end - 16) // 32) % nw, ((end - 1) // 32) % nw
    shift = ((end - 1) // 32 + 1) * 32 - end
    merged = (words[..., lo] << 32) | words[..., hi]
    state = (merged >> shift) & 0xFFFF
    values = codebook(state, cb)  # [tk, tn, 256] by trellis position
    tiles = torch.empty_like(values)
    tiles[..., tile_permutation()] = values
    return tiles.reshape(tk, tn, 16, 16).permute(0, 2, 1, 3).reshape(tk * 16, tn * 16)


def hadamard128(device):
    h = torch.ones(1, 1)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h * (1 / math.sqrt(128))).float().to(device)


def unpack_signs(packed):
    bits = packed.view(torch.int16).to(torch.int32) & 0xFFFF
    expanded = ((bits.unsqueeze(-1) >> torch.arange(16)) & 1).flatten()
    return (1.0 - 2.0 * expanded.float()).half()


def module_tensors(f, m):
    keys = set(f.keys())
    suh = f.get_tensor(m + ".suh") if m + ".suh" in keys else unpack_signs(f.get_tensor(m + ".su"))
    svh = f.get_tensor(m + ".svh") if m + ".svh" in keys else unpack_signs(f.get_tensor(m + ".sv"))
    cb = "mcg" if m + ".mcg" in keys else "mul1" if m + ".mul1" in keys else "3inst"
    return f.get_tensor(m + ".trellis"), suh, svh, cb


def decode(f, m, device="cuda"):
    """The dense weight [out, in] (f16) of EXL3 module m, as exllamav3's get_weight_tensor computes it."""
    trellis, suh, svh, cb = module_tensors(f, m)
    w = decode_rotated(trellis, cb).to(device)
    had = hadamard128(device)
    k, n = w.shape
    w = (had @ w.float().reshape(-1, 128, n)).reshape(k, n).half()
    w *= suh.to(device).unsqueeze(1)
    w = (w.float().reshape(-1, 128) @ had).reshape(k, n).half()
    w *= svh.to(device).unsqueeze(0)
    return w.T.contiguous().cpu()


def main():
    from exllamav3.modules.quant.exl3 import LinearEXL3

    d = Path(sys.argv[1])
    prefixes = sys.argv[2:]
    out = {}
    for fn in sorted(d.glob("*.safetensors")):
        with safe_open(str(fn), "pt") as f:
            for key in f.keys():
                m = key[: -len(".trellis")]
                if not key.endswith(".trellis") or not any(m.startswith(p) for p in prefixes):
                    continue
                trellis, suh, svh, cb = module_tensors(f, m)
                k, n = trellis.shape[0] * 16, trellis.shape[1] * 16
                marker = torch.tensor(0, dtype=torch.int32, device="cuda")
                lin = LinearEXL3(None, k, n, suh=suh.cuda(), svh=svh.cuda(), trellis=trellis.cuda(),
                                 mcg=marker if cb == "mcg" else None, mul1=marker if cb == "mul1" else None, key=m)
                rotated = lin.get_inner_weight_tensor().cpu()
                dense = lin.get_weight_tensor().T.contiguous().cpu()
                mine = decode_rotated(trellis, cb)
                assert torch.equal(mine.view(torch.int16), rotated.view(torch.int16)), m + ": rotated weights differ"
                ulps = (decode(f, m).view(torch.int16).int() - dense.view(torch.int16).int()).abs()
                assert ulps.max().item() <= 1, f"{m}: dense weights differ by {ulps.max().item()} ulp"
                print(f"{m}: {cb}, {trellis.shape[2] / 16} bits, rotated bit-identical, dense {(ulps > 0).sum().item()} of {ulps.numel()} 1-ulp differences")
                if not m.startswith("lm_head"):
                    out[m + ".rotated"] = rotated
                out[m + ".weight"] = dense
    (d / "sharplight-reference").mkdir(exist_ok=True)
    save_file(out, str(d / "sharplight-reference" / "dense.safetensors"))
    print(len(out), "tensors written")


if __name__ == "__main__":
    main()
