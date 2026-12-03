#!/usr/bin/env python3
"""Benchmarks §276.2 (#601), a copy of s600/table.py: ranges of the per-round medians of rows.sh output, one table row per arm. usage: table.py <out.txt>"""
import re, sys
arms, cur = {}, None
for line in open(sys.argv[1]):
    if line.startswith("=="):
        cur = line.split(None, 3)[3].strip() if len(line.split()) > 3 else "default"
        cur = cur.replace("--toggle ", "") or "default"
    elif m := re.match(r"decode G=1 B=(\d+): median ([\d.]+)", line):
        arms.setdefault(cur, {}).setdefault(int(m[1]), []).append(float(m[2]))
rows = sorted({b for a in arms.values() for b in a})
print("| rows | " + " | ".join(map(str, rows)) + " |")
print("|---|" + "---:|" * len(rows))
for arm, by in arms.items():
    cells = []
    for b in rows:
        v = by.get(b, [])
        cells.append("-" if not v else f"{min(v):.2f}" if min(v) == max(v) else f"{min(v):.2f}-{max(v):.2f}")
    print(f"| {arm} | " + " | ".join(cells) + " |")
