#!/usr/bin/env python3
"""#2412 A/B table: Sharplight on an MLX 6-bit file read as q6_1_g64 (results/q6) against q8_1_g64 (results/q8,
SHARPLIGHT_MLX_Q6=0), with mlx-lm's cells of the q6 run. Every cell is the faster of the passes (bench/s2236/report.py's merge).

usage: ab.py [results dir (default bench/results/s2412/Mac-mini)]     prints Markdown"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "s2236"))
import report  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "s2412", "Mac-mini")
q6, _, _ = report.merge(os.path.join(root, "q6"))
q8, _, _ = report.merge(os.path.join(root, "q8"))
POINTS = [("tg0", "decode, depth 0"), ("tg4096", "decode, depth 4K"), ("tg16384", "decode, depth 16K"),
          ("pp512", "prefill 512"), ("pp4096", "prefill 4K"), ("pp16384", "prefill 16K")]


def fmt(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


print("| Model | Point | `q6_1_g64` | `q8_1_g64` | q6 / q8 | mlx-lm | q6 / mlx-lm | q8 / mlx-lm |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for model, title in report.MODELS:
    name = f"{model}-mlx-6bit"
    a, b, m = q6.get((name, "sharplight-metal")), q8.get((name, "sharplight-metal")), q6.get((name, "mlx-metal"), {})
    if not a or not b:
        continue
    for key, label in POINTS:
        if key not in a or key not in b:
            continue
        x, y, z = a[key][0], b[key][0], m.get(key, (None,))[0]
        print(f"| {title} | {label} | {fmt(x)} | {fmt(y)} | {x / y:.2f}x | " +
              (f"{fmt(z)} | {x / z:.2f}x | {y / z:.2f}x |" if z else " | | |"))
