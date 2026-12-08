#!/usr/bin/env python3
"""#2445: the decode launches of a per-kernel profile (`bench/s2236/sharplight_profile.sh`, section "--- decode x64 profile") against
the bytes each one streams: weight matvecs read their weight once per token (rows x columns x bits / 8), a decode attention reads the
cached keys and values (depth x KV width x 2 bytes each, f16). Prints per class the launches and ms per step, the bytes per launch and
the rate in GB/s, and the step's total.

usage: kernels.py <profile> --depth N --kv-width W [--steps 64]
KV width = KV heads x head dimension (Qwen3-4B: 8 x 128 = 1024)."""
import re
import sys

BITS = {"q4_1_g64": 4.5, "q6_1_g64": 6.5, "q8_1_g64": 8.5, "q4_1": 5.0, "q4_0": 5.0, "q8_0": 8.5, "q4_k": 4.5, "q6_k": 6.5625, "bf16": 16, "f16": 16, "f32": 32}


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    depth, kv, steps = arg("--depth", 0), arg("--kv-width", 0), arg("--steps", 64)
    rows, on, total = {}, False, 0.0
    for line in open(sys.argv[1]):
        if line.startswith("--- "):
            on = line.startswith("--- decode")
            continue
        if not on:
            continue
        m = re.match(r"GPU time ([\d.]+) ms", line)
        if m:
            total = float(m.group(1))
            continue
        m = re.match(r"\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*)", line)
        if not m:
            continue
        ms, count, name = float(m.group(1)), int(m.group(2)), m.group(4)
        size = None
        shape = re.search(r"\[(\d+)→([\d+]+)\](x(\d+))?\s+(\S+)", name)
        if name.startswith("attention") and "combine" in name:
            key = "other launches"
        elif name.startswith("attention"):
            key, size = "attention (cached K + V)", depth * kv * 2 * 2
        elif shape and shape.group(5) in BITS:
            outputs = sum(int(x) for x in shape.group(2).split("+")) * int(shape.group(4) or 1)
            key = f"{name.split()[0]} [{shape.group(1)}→{shape.group(2)}]{shape.group(3) or ''} {shape.group(5)}"
            if "logits" in name:
                key = "logits " + key.split(" ", 1)[1]
            size = int(shape.group(1)) * outputs * BITS[shape.group(5)] / 8
        else:
            key = "other launches"
        r = rows.setdefault(key, [0.0, 0, size])
        r[0] += ms
        r[1] += count
    print(f"{'launch class':52s} {'per step':>8s} {'ms/step':>8s} {'MB/launch':>10s} {'GB/s':>6s}")
    streamed = 0.0
    for key, (ms, count, size) in sorted(rows.items(), key=lambda kv_: -kv_[1][0]):
        per = count / steps
        rate = f"{size * count / ms / 1e6:6.0f}" if size else ""
        mb = f"{size / 1e6:10.1f}" if size else ""
        streamed += (size or 0) * per
        print(f"{key:52s} {per:8.0f} {ms / steps:8.2f} {mb} {rate}")
    print(f"{'step':52s} {sum(r[1] for r in rows.values()) / steps:8.0f} {total / steps:8.2f} {streamed / 1e6:10.0f} {streamed / (total / steps) / 1e6:6.0f}")


if __name__ == "__main__":
    main()
