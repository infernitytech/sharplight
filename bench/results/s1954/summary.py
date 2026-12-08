#!/usr/bin/env python3
# #1954: medians over the rounds of steps.log: GPU ms per step (BatchBench's minimum), the down projection's profiled ms per step
# (480 launches = 48 layers x 10 reps) and its fastest launch. usage: summary.py bench/results/s1954/steps.log
import re, sys, statistics as st
rows = {}
cur = None
for line in open(sys.argv[1]):
    m = re.match(r"== (\w+?)_(\S+?)_\d+ ", line)
    if m:
        cur = (m.group(2), m.group(1)); rows.setdefault(cur, {"gpu": [], "down": [], "min": []}); continue
    if cur is None:
        continue
    m = re.match(r"\| 0 \|.*\| ([\d.]+) / ([\d.]+), ([\d.]+);", line)
    if m:
        rows[cur]["gpu"].append(float(m.group(3)))
    m = re.match(r"([\d.]+) ms [\d.]+% 480x min ([\d.]+) us matmul-id \[128x768→2048\].*\+epilogue fp4", line)
    if m:
        rows[cur]["down"].append(float(m.group(1)) / 10); rows[cur]["min"].append(float(m.group(2)))
print("| Step | form | GPU ms | down ms per step | min µs per launch |")
print("| --- | --- | ---: | ---: | ---: |")
for (spec, tag), v in sorted(rows.items(), key=lambda kv: (int(kv[0][0].split('+')[1].split('x')[0]), ["before", "yt1", "yt2"].index(kv[0][1]))):
    f = lambda a: f"{st.median(a):.2f}" if a else "-"
    print(f"| {spec} | {tag} | {f(v['gpu'])} | {f(v['down'])} | {st.median(v['min']):.1f} |" if v['min'] else f"| {spec} | {tag} | {f(v['gpu'])} | - | - |")
