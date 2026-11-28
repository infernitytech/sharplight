#!/usr/bin/env python3
"""Synthetic SpQR checkpoints packed by spqr_quant itself (see docs/model-support.md and tools/spqr-reference-dense.py).

  python tools/mk-tiny-spqr.py [<out-dir>]   (default ~/models/hf/quant/spqr-synth)

Random legacy SpQR tensors (3-bit weight codes, 3-bit first-order scale / zero codes per tile row, f16 second-order statistics per
16 x 16 tile, sparse f16 outliers, an input permutation) are compressed by spqr_quant 0.2.0's `QuantizedLinear.from_legacy`
(its `tensor_compress_interleaved`) into the stored layout. Variants: `csr-perm` (CSR outliers, permuted inputs), `ptcsr-perm`
(PTCSR outliers) and `csr-noperm` (empty in_perm). Each holds three modules of different shapes. Then run
tools/spqr-reference-dense.py <dir> --all for the reference weights.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from spqr_quant import QuantizedLinear
from spqr_quant.inference import ModelArgs, SparseStorageConfiguration, SPQRLegacy

SHAPES = {"model.layers.0.self_attn.q_proj": (64, 48), "model.layers.0.mlp.up_proj": (96, 64), "model.layers.0.mlp.down_proj": (48, 96)}


def legacy(m, n, permute, generator):
    tm, tn = m // 16, n // 16
    h = lambda *shape, scale=1.0, offset=0.0: (torch.rand(*shape, generator=generator) * scale + offset).half()
    w = torch.randint(0, 8, (m, n), generator=generator, dtype=torch.int8)
    w_s = torch.randint(0, 8, (tn * tm * 16,), generator=generator, dtype=torch.int8)
    w_z = torch.randint(0, 8, (tn * tm * 16,), generator=generator, dtype=torch.int8)
    # Second-order statistics per tile (index tile_j * tile_m + tile_i): scales of the scale / zero codes and their zero points.
    w_s_s, w_s_z = h(tn * tm, scale=0.004, offset=0.001), h(tn * tm, scale=3.0, offset=-1.0)
    w_z_s, w_z_z = h(tn * tm, scale=1.0, offset=0.2), h(tn * tm, scale=3.0, offset=-1.0)
    mask = torch.rand(m, n, generator=generator) < 0.03
    mask[3, :5] = True  # several outliers in one row
    rows, cols = mask.nonzero(as_tuple=True)
    offsets = torch.zeros(m + 1, dtype=torch.int32)
    offsets[1:] = torch.bincount(rows, minlength=m).cumsum(0).to(torch.int32)
    values = ((torch.rand(rows.numel(), generator=generator) - 0.5) * 0.2).half()
    perm = torch.randperm(n, generator=generator) if permute else None
    return SPQRLegacy(m=m, n=n, bits=3, W=w, beta1=16, beta2=16, W_s=w_s, W_z=w_z, W_s_s=w_s_s, W_s_z=w_s_z, W_z_s=w_z_s, W_z_z=w_z_z,
                      row_offsets=offsets, col_ids=cols.to(torch.int16), values=values, in_perm=perm)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "models/hf/quant/spqr-synth")
    for name, storage, permute in (("csr-perm", "csr", True), ("ptcsr-perm", "ptcsr", True), ("csr-noperm", "csr", False)):
        generator = torch.Generator().manual_seed(len(name))
        args = ModelArgs(bits=3, beta1=16, beta2=16, sparse_compression=SparseStorageConfiguration(storage))
        tensors, shapes = {}, {}
        for module, (m, n) in SHAPES.items():
            mod = QuantizedLinear.from_legacy(legacy(m, n, permute, generator), args, "cpu")
            parts = {"dense_weights": mod.dense_weights, "row_offsets": mod.row_offsets, "col_vals": mod.col_vals,
                     "in_perm": mod.in_perm if mod.in_perm is not None else torch.zeros(0, dtype=torch.int32)}
            for part, tensor in parts.items():
                tensors[f"{module}.{part}"] = tensor.detach().contiguous()
                shapes[f"{module}.{part}.shape"] = tensor.numel()
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(target / "model.safetensors"))
        config = {"model_type": "llama", "quantization_config": {"quant_method": "spqr", "bits": 3, "beta1": 16, "beta2": 16, "shapes": shapes}}
        (target / "config.json").write_text(json.dumps(config, indent=2))
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
