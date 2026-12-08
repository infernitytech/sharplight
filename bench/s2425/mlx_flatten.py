#!/usr/bin/env python3
"""#2425: MLX's Metal kernel headers as one source file, for bench/s2425/mlx_kernel.swift (Metal compiles MSL from a string at run time and
resolves no include paths).

usage: mlx_flatten.py <out.metal> [mlx include dir]
       (default: ~/.venvs/vllm-metal/lib/python3.12/site-packages/mlx/include, MLX 0.32.4)

Inlines utils.h and steel/attn/kernels/steel_attention_nax.h with every "mlx/..." include they name; system includes stay."""
import os
import re
import sys

ROOT = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/.venvs/vllm-metal/lib/python3.12/site-packages/mlx/include")
HEADERS = ["mlx/backend/metal/kernels/utils.h", "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"]
seen = set()


def inline(path):
    if path in seen:
        return ""
    seen.add(path)
    out = []
    for line in open(os.path.join(ROOT, path)):
        m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
        if m:
            out.append(inline(m.group(1)))
        elif line.strip() != "#pragma once":
            out.append(line)
    return "".join(out)


open(sys.argv[1], "w").write("".join(inline(h) for h in HEADERS))
