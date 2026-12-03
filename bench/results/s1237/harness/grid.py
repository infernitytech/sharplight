#!/usr/bin/env python3
"""#1237 tile sweep driver: builds every feasible cp.async decode tile for the Qwen3-8B NVFP4_GS shapes in parallel, then times them
serially (sweep.sh). Usage: grid.py <kernel.cu> <out.csv> [shape ...]   shapes: gateup o down qkv"""
import itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
k, out = sys.argv[1], sys.argv[2]
SHAPES = {  # name: env, T list per row band
    "gateup": dict(KK=4096, NN=12288, DUAL=1),
    "o": dict(KK=4096, NN=4096, DUAL=0),
    "down": dict(KK=12288, NN=4096, DUAL=0),
    "qkv": dict(KK=4096, NN=6144, DUAL=0, MULTI=3, O1=4096, O2=5120),
}
shapes = sys.argv[3:] or list(SHAPES)
BANDS = {32: [24, 32], 64: [40, 64]} if os.environ.get("FEW_T") else {32: [17, 24, 32], 64: [40, 48, 64]}
SMEM_SM, RES = 102400, 1024
def tiles(dual):
    for bm, bands in BANDS.items():
        for bmt in ([16, 32] if bm == 32 else [32, 64]):
            for wm in (1, 2, 4):
                if bmt // wm < 16: continue
                for bn in (32, 64, 128):
                    for wn in (1, 2, 4, 8):
                        tn = bn // wn
                        if tn < 8 or (dual and tn % 16): continue
                        if wm * wn > 8 or wm * wn < 2: continue
                        for st in (2, 3, 4, 5, 6):
                            smem = st * (bmt * 144 + bn * 144)
                            if smem > 99 * 1024: continue
                            fit = min(SMEM_SM // (smem + RES), 1536 // (wm * wn * 32), 32)
                            for mb in sorted({1, fit} if os.environ.get("FEW_MINB") else {1, 2, 3, 4, fit} & set(range(1, fit + 1))):
                                yield bm, (bmt, bn, wm, wn, st, mb)
jobs = []
for s in shapes:
    env = {k2: str(v) for k2, v in SHAPES[s].items()}
    for bm, t in tiles(SHAPES[s]["DUAL"] == 1):
        if s == "qkv" and (4096 % t[1] or 5120 % t[1]): continue
        jobs.append((s, env, bm, t))
def run(env, T, t, build=False):
    e = dict(os.environ, **env); 
    if build: e["BUILD_ONLY"] = "1"
    return subprocess.run(["./sweep.sh", k, str(T)] + [str(v) for v in t], env=e, capture_output=True, text=True).stdout.strip()
with ThreadPoolExecutor(48) as ex:
    list(ex.map(lambda j: run(j[1], 1, j[3], True), jobs))
with open(out, "a") as f:
    for s, env, bm, t in jobs:
        for T in BANDS[bm]:
            r = run(env, T, t)
            try: us = float(r.split(": ")[-1].split()[0])
            except Exception: us = float("nan")
            f.write(f"{s},{T},{','.join(map(str, t))},{us}\n"); f.flush()
