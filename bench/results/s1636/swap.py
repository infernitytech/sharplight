#!/usr/bin/env python3
"""swap.py <dump dir> <out dir> <git rev>: copies the dumps of the #1636 kernels with their kernel source replaced by <rev>'s file."""
import os, subprocess, sys
KS = ["attn_prefill_native", "gemm_f16_native", "gemm_fp8_decode", "gemm_fp8_native", "gemm_fp8_tma", "gemm_kq_native", "gemm_mmq_native", "gemm_moe_native"]
repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
src, out, rev = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
cur = {k: open(f"{repo}/src/Sharplight.Shaders/Kernels/{k}.cu").read() for k in KS}
old = {k: subprocess.run(["git", "-C", repo, "show", f"{rev}:src/Sharplight.Shaders/Kernels/{k}.cu"], capture_output=True, text=True, check=True).stdout for k in KS}
n = miss = 0
for f in sorted(os.listdir(src)):
    if not f.endswith(".cu"):
        continue
    k = next((k for k in KS if f.startswith(k + "_" + k + "_") or f.startswith(k + "_")), None)
    if k is None:
        continue
    text = open(os.path.join(src, f)).read()
    i = text.find(cur[k])
    if i < 0:
        miss += 1
        print("source not found in", f, file=sys.stderr)
        continue
    open(os.path.join(out, f), "w").write(text[:i] + old[k] + text[i + len(cur[k]):])
    n += 1
print(f"{n} swapped, {miss} without the current source")
