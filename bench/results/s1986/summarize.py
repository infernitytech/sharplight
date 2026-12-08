#!/usr/bin/env python3
"""#1986: summarize engine_ab.sh outputs (step/r<rows>_<variant>.txt): wall min / median per pass and per-layer µs of the FP4 GEMMs / attention."""
import glob, os, re, sys, collections
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'step')
KEYS = [('gate/up', r'matmul2 \[\d+→\d+\]x2 .*gemm_fp4_native'), ('down', r'matmul \[12288→4096\].*gemm_fp4_native'),
        ('q/k/v', r'matmul \[4096→4096\+1024\+1024\].*gemm_fp4_native'), ('o', r'matmul \[4096→4096\] .*gemm_fp4_native'),
        ('attention', r'attn_prefill_native')]
for f in sorted(glob.glob(os.path.join(d, 'r*_*.txt')), key=lambda p: (int(re.search(r'r(\d+)_', p).group(1)), p)):
    txt = open(f).read()
    walls = re.findall(r'^\| 0 \| \d+ \(1\) \| [\d.]+ \| [\d /]+ \| ([\d.]+) / ([\d.]+),', txt, re.M)
    per = collections.defaultdict(list)
    for line in txt.splitlines():
        m = re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x', line)
        if not m:
            continue
        for k, rx in KEYS:
            if re.search(rx, line):
                per[k].append(float(m.group(1)) * 1000 / int(m.group(2)))
    cells = ' '.join(f"{k} {sum(v) / len(v):.1f}" for k, v in per.items())
    print(f"{os.path.basename(f)[:-4]:14} wall min/med {' ; '.join('/'.join(w) for w in walls):40} | {cells}")
