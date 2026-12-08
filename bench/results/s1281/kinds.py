#!/usr/bin/env python3
# usage: kinds.py raw-<label>.txt — sums a 2-run ProfileReport by kernel kind (first word of the name; natten ops listed per op), per run.
import re, sys, collections
tot = collections.Counter(); cnt = collections.Counter(); natten = []
for line in open(sys.argv[1]):
    m = re.match(r"\s+([0-9.]+) ms\s+[0-9.]+%\s+(\d+)x\s+min\s+[0-9.]+ us\s+(\S+)\s*(\S*)", line)
    if not m:
        continue
    ms, n, kind, name = float(m[1]), int(m[2]), m[3], m[4]
    if kind.startswith("dense_f32:natten"):
        kind = "dense_f32:natten-qkv"
    tot[kind] += ms / 2; cnt[kind] += n // 2
    if kind.startswith("natten"):
        natten.append((name, ms / 2))
all_ms = sum(tot.values())
print(f"total {all_ms:.1f} ms per run")
for k, v in tot.most_common(15):
    print(f"  {k:28s} {v:8.2f} ms {100*v/all_ms:5.1f} %  {cnt[k]} launches")
print("natten per op (ms per run):", " ".join(f"{n.split('_')[-1]}:{v:.2f}" for n, v in natten))
