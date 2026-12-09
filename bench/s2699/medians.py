#!/usr/bin/env python3
"""#2699: medians of bench/s2699/sweep.sh output (stdin or files) as a markdown table: one row per model / prompt, one column per target."""
import collections
import fileinput
import statistics

runs = collections.defaultdict(list)
targets = []
for line in fileinput.input():
    parts = line.rstrip("\n").split("\t")
    if len(parts) != 4 or not parts[3]:
        continue
    model, target, prompt, rate = parts[0], int(parts[1]), int(parts[2]), float(parts[3])
    runs[(model, prompt, target)].append(rate)
    if target not in targets:
        targets.append(target)
print("| Model | prompt | " + " | ".join(str(t) for t in targets) + " |")
print("| --- | ---: | " + " | ".join("---:" for _ in targets) + " |")
for model, prompt in dict.fromkeys((m, p) for m, p, _ in runs):
    base = statistics.median(runs[(model, prompt, targets[0])])
    cells = []
    for t in targets:
        values = runs.get((model, prompt, t))
        if not values:
            cells.append("")
            continue
        median = statistics.median(values)
        cells.append(f"{median:,.0f}" + ("" if t == targets[0] else f" ({(median / base - 1) * 100:+.1f} %)"))
    print(f"| {model} | {prompt} | " + " | ".join(cells) + " |")
