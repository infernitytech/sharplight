#!/usr/bin/env python3
"""Summarizes run.sh outputs: python3 summarize.py <dir> [prefix].

Per run: first audio, the measured answer's first token2wav chunk (the second "first chunk" line; the first is the warm-up answer's) split
into device / estimator host parts, the mean of its later chunks, swap-ins / swap-outs (16 KB pages) over the run, peak RSS and swap used."""
import glob
import os
import re
import sys

out = sys.argv[1]
prefix = sys.argv[2] if len(sys.argv) > 2 else ""


def num(pattern, text, default=float("nan")):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


rows = []
for log in sorted(glob.glob(os.path.join(out, prefix + "*.log"))):
    label = os.path.basename(log)[:-4]
    text = open(log, errors="replace").read()
    report = open(log[:-4] + ".report").read() if os.path.exists(log[:-4] + ".report") else ""
    first_audio = num(r"first audio after ([0-9.]+) s", report + text)
    chunks = [line for line in text.splitlines() if line.startswith("[t2w-timing]")]
    firsts = [i for i, line in enumerate(chunks) if " first chunk " in line]
    if len(firsts) < 2:
        continue
    measured = chunks[firsts[1]:]
    first = measured[0]
    later = [c for c in measured[1:] if " 50 frames" in c]
    total = num(r"chunk \d+ frames: ([0-9.]+) ms", first)
    device = num(r"device ([0-9.]+) ms", first)
    read = num(r"CacheRead ([0-9.]+) ms", first)
    inputs = num(r"CacheInput ([0-9.]+) ms", first)
    append = num(r"CacheAppend ([0-9.]+) ms", first)
    est_wall = num(r"Estimator \d+x \(\d+ seg\) wall ([0-9.]+)", first)
    est_wait = num(r"Estimator \d+x \(\d+ seg\) wall [0-9.]+ gpu [0-9.]+ wait ([0-9.]+)", first)
    queued = num(r"Estimator \d+x \(\d+ seg\) wall [0-9.]+ gpu [0-9.]+ wait [0-9.]+ ms \((\d+) queued", first)
    later_mean = sum(num(r"frames: ([0-9.]+) ms", c) for c in later) / len(later) if later else float("nan")
    swapins = swapouts = 0
    vm = log[:-4] + ".vm"
    if os.path.exists(vm):
        skip = 0
        for line in open(vm).read().splitlines():
            # vm_stat repeats its header every ~20 lines, each time followed by a line of totals since boot; the other lines are deltas.
            if line.startswith("Mach"):
                skip = 3
            skip -= 1
            cols = line.split()
            if skip < 0 and len(cols) > 22 and cols[0].isdigit():
                swapins += int(cols[20])
                swapouts += int(cols[21])
    peak_rss = peak_swap = 0.0
    rss = log[:-4] + ".rss"
    if os.path.exists(rss):
        for line in open(rss):
            cols = line.split()
            if len(cols) >= 3:
                peak_rss = max(peak_rss, int(cols[1]) / 1048576)
                peak_swap = max(peak_swap, float(cols[2].rstrip("M")) / 1024)
    failed = "FAIL" if "[FAIL]" in text else ""
    rows.append((label, first_audio, total, device, read, inputs, append, est_wall - est_wait, queued, later_mean,
                 swapins * 16 / 1024, swapouts * 16 / 1024, peak_rss, peak_swap, failed))

print("| run | first audio s | 1st chunk ms | device | cache read | cache input | cache append | estimator host | queued runs | later chunks ms | swap-in MB | swap-out MB | peak RSS GB | swap used GB | |")
print("| --- " * 15 + "|")
for r in rows:
    print("| " + " | ".join(r[0:1] + tuple(f"{v:.2f}" if i == 0 else f"{v:.0f}" if isinstance(v, float) and i < 12 else f"{v:.1f}" if isinstance(v, float) else str(v)
                                         for i, v in enumerate(r[1:]))) + " |")
