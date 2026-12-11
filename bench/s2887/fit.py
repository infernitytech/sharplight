#!/usr/bin/env python3
"""#2887: replays GraphLowerer.NativeF16Estimate (tensor-copy form) over all.sh's measurements: which configuration the estimate picks per
row count and shape, how far that is off the fastest measured one, for a speed of the H_CFG 4 tile (argv: all.sh output, the H_CFG 4
tile 'BMxBNxSTAGES', speeds to try). usage: fit.py out.txt 64x128x4 [0.5 0.6 ...]"""
import math, re, sys
SMS = 188
MINGAIN = float(__import__("os").environ.get("MINGAIN", "0.05"))
rows_ms = {}
for line in open(sys.argv[1]):
    m = re.match(r'(\d+):k(\d+)n(\d+)_(\S+)\s+([\d.]+) ms', line)
    if m:
        rows_ms[(int(m[1]), int(m[2]), int(m[3]), m[4])] = float(m[5])
tile4 = sys.argv[2]; bm4, bn4, _ = (int(v) for v in tile4.split('x'))
CFG = {0: (128, 256, 1.0), 1: (128, 128, 0.86), 3: (64, 256, 0.78)}
def name(c, sk): return (f'c{c}' if c != 4 else f't{tile4}') + f'_k{int(sk)}'
def div(a, b): return -(-a // b)
def sk_blocks(tiles, tt, ks):
    full = 0 if tt < 2 or tt > 16 or tt > SMS else SMS - SMS % tt
    if full == 0: return 0, False
    whole = (tiles // full - 1) * full if tiles >= 2 * full else 0
    if (tiles - whole) * ks < full * 8:
        b = round(tiles * math.sqrt(ks) / tt) * tt
        return min(max(b, max(2, tt)), full), True
    return full, False
def walk(tiles, tt, ks):
    b, fewer = sk_blocks(tiles, tt, ks)
    if b == 0: return math.inf
    if fewer: return div(tiles * ks, b) * 1.0 + 2 + 1.0 * b / tiles
    whole = (tiles // b - 1) * b if tiles >= 2 * b else 0
    shared = (tiles - whole) * ks
    if shared < b * 8: return math.inf
    return whole // b * ks + div(shared, b) + 8
def estimate(rows, n, k, cfg):
    ks = k // 64; bw, bs, wc, sc = math.inf, math.inf, None, None
    for c, (bm, bn, sp) in cfg.items():
        tt = div(rows, bm); tiles = tt * div(n, bn)
        whole = div(tiles, SMS) * bm * bn / sp
        w = walk(tiles, tt, ks); shared = w / ks * bm * bn / sp
        if whole < bw: bw, wc = whole, c
        if shared < bs: bs, sc = shared, c
    return (sc, True) if bs < bw * (1 - MINGAIN) else (wc, False)
for s4 in [None] + [float(v) for v in sys.argv[3:]]:
    cfg = dict(CFG)
    if s4 is not None: cfg[4] = (bm4, bn4, s4)
    tot_pick = tot_best = 0; lines = []; logs = []
    for (r, k, n) in sorted({(a, b, c) for (a, b, c, _) in rows_ms}):
        cands = {v: t for (a, b, c, v), t in rows_ms.items() if (a, b, c) == (r, k, n) and (v.startswith('c') or v.startswith(f't{tile4}'))}
        best = min(cands, key=cands.get); c, sk = estimate(r, n, k, cfg); pick = name(c, sk)
        tp = cands.get(pick, math.nan); tot_pick += tp; tot_best += cands[best]; logs.append(math.log(tp / cands[best]))
        lines.append(f'  {r:5d} [{k}->{n}] pick {pick:14s} {tp*1e3:7.1f} us  best {best:14s} {cands[best]*1e3:7.1f} us  {tp / cands[best]:.3f}')
    print(f'speed4 {s4}: sum picks {tot_pick*1e3:.1f} us, sum best {tot_best*1e3:.1f} us ({tot_pick / tot_best:.3f}), mean pick / best {math.exp(sum(logs) / len(logs)):.3f}, worst {math.exp(max(logs)):.3f}')
    print('\n'.join(lines))
