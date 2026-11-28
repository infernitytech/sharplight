#!/usr/bin/env python3
"""Reference dense weights of a SpQR checkpoint (quant_method spqr; see docs/model-support.md).

  python tools/spqr-reference-dense.py <model-dir> <module-prefix> [<module-prefix> ...]
  python tools/spqr-reference-dense.py <model-dir> --all

Uses spqr_quant 0.2.0 itself (pip install spqr_quant; its import JIT-builds the CUDA extension, so it needs nvcc and a GPU): every
module becomes a `QuantizedLinear` from the stored dense_weights / row_offsets / col_vals / in_perm, `dequantize()` (the library's
host decoder) gives the [N, K] f16 matrix in the permuted input order, and column j is moved to input in_perm[j]. The permutation
convention is checked against the library's CUDA matvec (`forward`, which reads x[in_perm[j]] for column j) on a random input.
Written to <model-dir>/sharplight-reference/dense.safetensors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from spqr_quant import QuantizedLinear


def permutation(in_perm):
    return torch.from_numpy(in_perm.numpy().view(np.uint16).astype(np.int64))


def dense(f, module, config):
    t = lambda suffix: f.get_tensor(module + suffix)
    weights, offsets, col_vals = t(".dense_weights"), t(".row_offsets"), t(".col_vals")
    in_perm = t(".in_perm") if module + ".in_perm" in f.keys() else torch.zeros(0, dtype=torch.int32)
    if in_perm.numel() > 0:
        n = in_perm.numel() * 2
        m = weights.numel() * 16 // n
    else:
        m = offsets.numel() - 1
        if (weights.numel() * 16) % m != 0:
            m *= 16
        n = weights.numel() * 16 // m
    mod = QuantizedLinear(m, n, config["bits"], config["beta1"], config["beta2"], weights, offsets, col_vals,
                          in_perm if in_perm.numel() > 0 else None)
    deq = mod.dequantize()
    w = torch.empty_like(deq)
    perm = permutation(in_perm) if in_perm.numel() > 0 else torch.arange(n)
    w[:, perm] = deq
    # The kernel multiplies column j by x[in_perm[j]]: y = deq @ x[perm] = w @ x.
    gpu = mod.to("cuda")
    x = torch.randn(n, dtype=torch.float16)
    y = gpu.forward(x.view(1, 1, n).cuda()).float().cpu().flatten()
    want = w.float() @ x.float()
    err = ((y - want).norm() / want.norm()).item()
    print(f"{module}: [{m}, {n}] nnz {col_vals.numel()} {'CSR' if offsets.numel() == m + 1 else 'PTCSR'}, kernel vs dense rel. err {err:.2e}")
    assert err < 2e-3, "the library's matvec disagrees with the dense weight"
    return w.contiguous()


def main():
    root = Path(sys.argv[1])
    config = json.loads((root / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "spqr"
    out = {}
    with safe_open(str(root / "model.safetensors"), "pt") as f:
        modules = sys.argv[2:]
        if modules == ["--all"]:
            modules = sorted(k[: -len(".dense_weights")] for k in f.keys() if k.endswith(".dense_weights"))
        for module in modules:
            out[module + ".weight"] = dense(f, module, config)
    target = root / "sharplight-reference"
    target.mkdir(exist_ok=True)
    save_file(out, str(target / "dense.safetensors"))
    print(f"wrote {len(out)} weights to {target / 'dense.safetensors'}")


if __name__ == "__main__":
    main()
