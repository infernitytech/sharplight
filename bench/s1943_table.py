#!/usr/bin/env python3
"""#1943: per-category decode-step table of a Sharplight profile (BatchBench --profile, docs/benchmarks/1943.md) next to vLLM's
(bench/s54_vllm_decode_profile.py output, its "full step" table: range start to next range start, so LM head and sampler included).

usage: s1943_table.py <sl profile.txt> <vllm profile.txt> [--trace <vllm torch trace .json.gz>]

Categories: q/k/v, o, gate/up, down, LM head, other GEMMs (Gemma's per-layer embedding products), attention (+ combine), norms / rope /
quantize / cache writes, sampling, other. Per category: µs per step (Sharplight: profile sum / profiled steps, serialized launches;
vLLM: summed kernel time per step). Host gap: Sharplight wall min - GPU min of the timed step; vLLM: GPU idle inside the step period.

vLLM's projection GEMMs share one kernel name; with --trace they are split by their order inside each step window (four per layer:
q/k/v, o, gate/up, down; the bf16 GEMM over the vocabulary is the LM head). Without it they are reported as one "projections" row.
"""
import argparse, gzip, json, re
from collections import defaultdict

CATS = ["q/k/v", "o", "gate/up", "down", "projections", "LM head", "other GEMMs", "attention", "norms/rope/quantize", "sampling", "other"]


def sl_rows(path):
    steps, rows, timed = None, [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("| ") and re.match(r"\| \d+ \|", line):
            m = re.search(r"\| ([\d.]+) / ([\d.]+), ([\d.]+); mean", line)
            if m and timed is None:
                timed = (float(m.group(1)), float(m.group(3)))
        m = re.match(r"\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+[\d.]+ us\s+(.*)$", line)
        if m:
            rows.append((float(m.group(1)), int(m.group(2)), m.group(3)))
    # profiled steps: the LM head runs once per step
    heads = [c for ms, c, n in rows if re.search(r"→(\d+)\]", n) and int(re.search(r"→(\d+)\]", n).group(1)) >= 32768 and "x→" not in n]
    steps = heads[0] if heads else 20
    return rows, steps, timed


def sl_category(name, hidden, inter):
    if name.startswith("attention"):
        return "attention"
    if name.startswith("sample"):
        return "sampling"
    if " x→" in name or "quantize" in name or "to_f16" in name or "range_unscale" in name and "f16 range" not in name:
        return "norms/rope/quantize"
    m = re.match(r"matmul2? (?:multi )?\[(\d+)→([\d+]+)\]", name)
    if m:
        k, outs = int(m.group(1)), m.group(2)
        if name.startswith("matmul2"):
            return "gate/up"
        if "+" in outs:
            return "q/k/v"
        n = int(outs)
        if n >= 32768:
            return "LM head"
        if " f16 " in name and (k < 1024 or n < 1024):
            return "other GEMMs"
        if n == hidden:
            return "down" if k == inter else "o"
        return "q/k/v"
    if re.search(r"Norm|rope|cache_write|fused\[|gather", name):
        return "norms/rope/quantize"
    return "other"


def vllm_rows(path):
    rows, period, idle, wall = [], None, None, None
    on = False
    for line in open(path, encoding="utf-8"):
        m = re.match(r"wall decode step .*: ([\d.]+) ms", line)
        if m:
            wall = float(m.group(1))
        m = re.match(r"full step .*period ([\d.]+) ms, kernel sum ([\d.]+) ms, GPU idle ([\d.]+) ms", line)
        if m:
            on, period, idle = True, float(m.group(1)), float(m.group(3))
            continue
        if on:
            m = re.match(r"\s*([\d.]+) ms\s+[\d.]+%\s+([\d.]+)x\s+[\d.]+ us/call\s+(.*)$", line)
            if not m:
                break
            rows.append((float(m.group(1)), float(m.group(2)), m.group(3)))
    return rows, period, idle, wall


def vllm_category(name, per_call_us):
    n = name
    if re.search(r"attention|flash_fwd|kernel_mha|reduce_segments|unified_attention|xqa|decode_attention", n):
        return "attention"
    if re.search(r"sample|gumbel|topk|top_k|argmax|softmax", n, re.I):
        return "sampling"
    if re.search(r"rms_norm|quant|rotary|rope|reshape_and_cache|cvt_fp16_to_fp4|silu|gelu|triton_|fused_add", n):
        return "norms/rope/quantize"
    if re.search(r"gemm|Gemm|marlin|Marlin|cutlass|wmma|scaled_mm|mma", n):
        return "LM head" if per_call_us > 300 else "projections"
    return "other"


def split_projections(trace, seqs, skip):
    """µs per step of the projection GEMMs by position (q/k/v, o, gate/up, down) from the torch trace."""
    t = json.load(gzip.open(trace, "rt") if trace.endswith(".gz") else open(trace))
    ev = sorted((e for e in t["traceEvents"] if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    marker = f"execute_context_0(0)_generation_{seqs}({seqs})"
    steps = sorted((e for e in t["traceEvents"] if e.get("cat") == "gpu_user_annotation" and e.get("name") == marker), key=lambda e: e["ts"])[skip:]
    out = defaultdict(float)
    i = 0
    for st, nx in zip(steps, steps[1:]):
        k = 0
        while i < len(ev) and ev[i]["ts"] < st["ts"]:
            i += 1
        j = i
        while j < len(ev) and ev[j]["ts"] < nx["ts"]:
            e = ev[j]
            if vllm_category(e["name"], e["dur"]) == "projections":
                if re.search(r"cutlass_80|wmma_tensorop_bf16_s161616gemm_bf16_32x32|wmma.*32x32", e["name"]) and "Kernel2" in e["name"]:
                    out["other GEMMs"] += e["dur"]
                else:
                    out[("q/k/v", "o", "gate/up", "down")[k % 4]] += e["dur"]
                    k += 1
            j += 1
    m = len(steps) - 1
    return {c: us / m for c, us in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sl")
    ap.add_argument("vllm")
    ap.add_argument("--trace")
    ap.add_argument("--seqs", type=int)
    ap.add_argument("--skip", type=int, default=5)
    a = ap.parse_args()
    rows, steps, timed = sl_rows(a.sl)
    # hidden size: the most common output width of single matmuls; intermediate: the largest K
    widths, ks = defaultdict(int), []
    for ms, c, n in rows:
        m = re.match(r"matmul \[(\d+)→(\d+)\]", n)
        if m and int(m.group(2)) < 32768:
            widths[int(m.group(2))] += c
            ks.append(int(m.group(1)))
    hidden = max(widths, key=widths.get) if widths else 0
    inter = max(ks) if ks else 0
    sl = defaultdict(float)
    for ms, c, n in rows:
        sl[sl_category(n, hidden, inter)] += ms * 1000 / steps
    vrows, period, idle, wall = vllm_rows(a.vllm)
    vl = defaultdict(float)
    for ms, calls, n in vrows:
        vl[vllm_category(n, ms * 1000 / max(calls, 1e-9))] += ms * 1000
    if a.trace:
        parts = split_projections(a.trace, a.seqs, a.skip)
        if parts:
            vl.pop("projections", None)
            for c, us in parts.items():
                vl[c] += us
    print("| kernels | Sharplight µs | vLLM µs | Sharplight − vLLM |")
    print("|---|---:|---:|---:|")
    for c in CATS:
        if sl.get(c, 0) or vl.get(c, 0):
            print(f"| {c} | {sl.get(c, 0):.0f} | {vl.get(c, 0):.0f} | {sl.get(c, 0) - vl.get(c, 0):+.0f} |")
    slsum, vsum = sum(sl.values()), sum(vl.values())
    gap = (timed[0] - timed[1]) * 1000 if timed else 0
    print(f"| kernel sum | {slsum:.0f} | {vsum:.0f} | {slsum - vsum:+.0f} |")
    print(f"| host gaps (GPU idle in the step) | {gap:.0f} | {idle * 1000:.0f} | |")
    vstep = min(x for x in (period, wall) if x)
    print(f"| step (Sharplight wall min; vLLM min of period {period:.2f} / unprofiled wall {wall or 0:.2f} ms) | {timed[0] * 1000:.0f} | {vstep * 1000:.0f} | **{vstep / timed[0]:.3f}x** |")


if __name__ == "__main__":
    main()
