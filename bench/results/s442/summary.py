#!/usr/bin/env python3
"""Tables of bench/results/s442: engine tok/s / ITL per model, slots, lanes, form and round."""
import glob, os, re, sys
d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))  # e.g. bench/results/s602
rows = {}
for f in sorted(glob.glob(os.path.join(d, "*-r*.txt"))):
    m = re.match(r"(\w+)-(pipeline|one-gpu|local2)-s(\d+)-r(\d+)\.txt", os.path.basename(f))
    if not m:
        continue
    model, form, slots, rnd = m.group(1), m.group(2), int(m.group(3)), m.group(4)
    for line in open(f):
        e = re.match(r"engine G=(\d+) slots=\d+ requests=\d+ gen=\d+: median ([\d.]+) tok/s .*ITL median ([\d.]+) ms", line)
        if e:
            rows.setdefault((model, form, slots, int(e.group(1))), []).append((rnd, float(e.group(2)), float(e.group(3))))
print("| model | form | slots | lanes (slots each) | tok/s per round | ITL ms per round |")
print("|---|---|---:|---|---:|---:|")
for (model, form, slots, g), v in sorted(rows.items()):
    v.sort()
    print(f"| {model} | {form} | {slots} | {g} ({slots // g}) | {', '.join(f'{x[1]:.0f}' for x in v)} | {', '.join(f'{x[2]:.2f}' for x in v)} |")
