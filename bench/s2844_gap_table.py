#!/usr/bin/env python3
"""#2844: #2351's decode-step gap table (GPU ms per step: total, MoE GEMMs + routing, dense GEMMs, delta rule, attention) from the
per-kernel profiles of bench/results/s1021/profile.sh, Sharplight and vLLM put through the same categories.

Sharplight: the BatchBench --profile section ("--- profile batch R"; ms over the profiled steps / 20). vLLM: the first table of
bench/s54_vllm_decode_profile.py (the annotated decode ranges; per-step ms). Kernel name rules below; everything else counts in the total only.

usage: python3 bench/s2844_gap_table.py <prof dir> [<prof dir>...]   (files sl_<name>_decode<R>.txt / vllm_<name>_decode<R>.txt;
       a name like qwen4-nvfp4.r64 or qwen4-nvfp4 with an .r<R> suffix on the file is taken as is)
"""
import glob
import os
import re
import sys

SL = [("moe", r"^matmul-id|^moe-"), ("dense", r"^matmul"), ("delta", r"delta_rule"), ("attn", r"^attention")]
VLLM = [("moe", r"GroupProblemShape|fused_moe|marlin_moe|moe::|moe_align|count_and_sort|tensorrt_llm::kernels::cutlass_kernels|cvt_fp16_to_fp4|"
                r"topkGating|moe_sum|_moe_"),
        ("dense", r"gemm|gemv|splitKreduce|nvjet|cublas|cutlass"),
        ("delta", r"delta_rule"),
        ("attn", r"attention|_qsa_|flash|paged|fmha")]
ROW = re.compile(r"^\s*([\d.]+) ms\s+[\d.]+%\s+([\d.]+)x\s+(?:min\s+)?[\d.]+ us(?:/call)?\s+(.*)$")


def categorize(rows, rules):
    out = {k: 0.0 for k, _ in rules}
    for ms, name in rows:
        for k, rx in rules:
            if re.search(rx, name):
                out[k] += ms
                break
    return out


def sharplight(path):
    rows, steps, on = [], 20, False
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("--- profile batch"):
            on = True
            continue
        if on and line.startswith("profile scale"):
            break
        m = ROW.match(line)
        if on and m:
            rows.append((float(m.group(1)) / steps, m.group(3)))
    total = sum(ms for ms, _ in rows)
    unprof = re.search(r"unprofiled before ([\d.]+) min", open(path, encoding="utf-8", errors="replace").read())
    return total, categorize(rows, SL), float(unprof.group(1)) if unprof else None


def vllm(path):
    rows, on = [], False
    for line in open(path, encoding="utf-8", errors="replace"):
        if re.match(r"\d+ x execute_context_0\(0\)_generation_", line):
            on = True
            continue
        if on and (line.startswith("full step") or not line.strip()):
            break
        m = ROW.match(line)
        if on and m:
            rows.append((float(m.group(1)), m.group(3)))
    total = sum(ms for ms, _ in rows)
    wall = re.search(r"wall decode step \(no profiler, best of 3\): ([\d.]+) ms", open(path, encoding="utf-8", errors="replace").read())
    return total, categorize(rows, VLLM), float(wall.group(1)) if wall else None


def main():
    print("| profile | rows | total (top kernels) | MoE GEMMs + routing | dense GEMMs | delta rule | attention | Sharplight unprofiled GPU min / vLLM wall step |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    seen = set()
    for d in sys.argv[1:]:
        for sl in sorted(glob.glob(os.path.join(d, "sl_*_decode*.txt"))):
            if sl.endswith(".tokens.jsonl"):
                continue
            base = os.path.basename(sl)[3:]
            v = os.path.join(d, "vllm_" + base)
            rows = re.search(r"_decode(\d+)", base).group(1)
            if not os.path.exists(v):
                continue
            a, ca, ua = sharplight(sl)
            b, cb, ub = vllm(v)
            if a == 0 or b == 0:
                continue
            key = (d, rows, round(a, 3), round(b, 3))
            if key in seen:  # #2351's prof folder holds each run twice (<name>_decode<R>.txt and its .r<R> copy)
                continue
            seen.add(key)
            cell = lambda x, y: f"{x:.1f} / {y:.1f}"
            print(f"| {base[:-4]} | {rows} | {cell(a, b)} | {cell(ca['moe'], cb['moe'])} | "
                  f"{cell(ca['dense'], cb['dense'])} | {cell(ca['delta'], cb['delta'])} | {cell(ca['attn'], cb['attn'])} | "
                  f"{ua if ua is not None else '-'} / {ub if ub is not None else '-'} |")


if __name__ == "__main__":
    main()
