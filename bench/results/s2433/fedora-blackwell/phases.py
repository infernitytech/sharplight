# #2433: Poisson-phase summary of a [sched] trace (bench/s2433 layout: closed 4/16/64, then Poisson 4/16/64).
# Phases are cut at steps without decode rows after the closed c64 loop; per Poisson phase: the stream-weighted step-time
# percentiles (each step counts once per decoding stream: p99w.py of #2432), whole-prompt steps beside decoding streams,
# split parts by kind, the prompt-bearing steps by token tiles (128 rows) and the tail steps.
import re, sys, gzip, collections, numpy as np
f = sys.argv[1]
L = [l for l in (gzip.open(f, 'rt', errors='replace') if f.endswith('.gz') else open(f, errors='replace')) if l.startswith('[sched]')]
rows = []
for l in L:
    m = re.match(r'\[sched\]\s+([\d.]+) ms rows\s+(\d+) decode\s+(\d+)', l)
    if m:
        rows.append((float(m[1]), int(m[2]), int(m[3]), l))
last = max(i for i, r in enumerate(rows) if r[2] >= 50)
# Poisson phases: runs of steps with decode rows separated by >= 3 steps without (a phase boundary: warm-up waves)
phases, cur, zeros = [], [], 0
for r in rows[last + 1:]:
    if r[2] == 0:
        zeros += 1
        continue
    if zeros >= 3 and len(cur) > 200:
        phases.append(cur); cur = []
    zeros = 0
    cur.append(r)
if len(cur) > 200:
    phases.append(cur)
for k, ph in enumerate(phases):
    ms = np.array([r[0] for r in ph]); d = np.array([r[2] for r in ph])
    w = np.repeat(ms, d)
    whole = [r for r in ph if ' P' in r[3] and 'split' not in r[3] and r[1] - r[2] >= 900]
    kinds = collections.Counter(('tail' if ' tail' in r[3] else 'even') + (' warm-up' if 'warm-up' in r[3] else '') for r in ph if 'split' in r[3])
    tiles = collections.defaultdict(list)
    for r in ph:
        if ' P' in r[3] and r[1] - r[2] > 64:
            tiles[(r[1] + 127) // 128].append(r[0])
    tails = [r[0] for r in ph if ' tail' in r[3] and r[1] - r[2] <= 64]
    print(f'phase {k}: steps {len(ph)}, max decode {d.max()}, mean decode {d.mean():.1f}, weighted p50/95/99/99.5 '
          f'{np.percentile(w, [50, 95, 99, 99.5]).round(1).tolist()}')
    print(f'  whole prompts beside decoders: {len(whole)} (median {np.median([r[0] for r in whole]) if whole else 0:.1f} ms); split steps: {dict(kinds)}')
    print('  prompt steps by tiles (n, median ms): ' + ', '.join(f'{t}: {len(v)} / {np.median(v):.1f}' for t, v in sorted(tiles.items())))
    if tails:
        print(f'  tail steps: {len(tails)}, median {np.median(tails):.1f} ms')
