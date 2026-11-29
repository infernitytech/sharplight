#!/usr/bin/env python3
"""Best-of-2 tables of the s198 runs: MatMulPrefill (def vs nat per type / rows / shape) and Qwen3-8B prefill (per variant)."""
import glob, re, os, collections
os.chdir(os.path.dirname(os.path.abspath(__file__)))
mb = collections.defaultdict(list)
for f in glob.glob("mb_*_rows*.txt"):
    tag = re.match(r"mb_([a-z]+)\d_rows(\d+)", os.path.basename(f))
    for line in open(f):
        m = re.match(r"BENCH matmul (\S+) T=(\d+) (\S+)\s+([\d.]+) ms", line)
        if m:
            mb[(m[1], int(m[2]), m[3], tag[1])].append(float(m[4]))
print("## MatMulPrefill, best of 2, ms (def = defaults, nat = int8 MMA GEMM from 65 rows incl. Q6_K)")
for t in ("q4_k", "q5_k", "q6_k"):
    rows = sorted({k[1] for k in mb if k[0] == t})
    shapes = list(dict.fromkeys(k[2] for k in sorted(mb, key=lambda k: k[2]) if k[0] == t))
    print(f"\n{t}: | shape | " + " | ".join(f"{r} def | {r} nat | nat/def" for r in rows) + " |")
    for s in ["5120->17408", "17408->5120", "5120->6144", "4096->14336", "14336->4096", "4096->4096"]:
        cells = []
        for r in rows:
            d, n = min(mb.get((t, r, s, "def"), [float("nan")])), min(mb.get((t, r, s, "nat"), [float("nan")]))
            cells.append(f"{d:.3f} | {n:.3f} | {n / d:.2f}x")
        print(f"| {s} | " + " | ".join(cells) + " |")
def e2e(d, base, variants, title):
    r = collections.defaultdict(list)
    for f in glob.glob(f"{d}/e2e_*_r*.txt"):
        v = re.match(r"e2e_([a-z0-9]+)_r\d", os.path.basename(f))[1]
        for line in open(f):
            m = re.match(r"\[N=(\d+)\] prefill \d+ tok: best [\d.]+ ms = ([\d.]+) tok/s.*prefill median of 5: [\d.]+ ms = ([\d.]+)", line)
            if m:
                r[(int(m[1]), v)].append((float(m[2]), float(m[3])))
    if not r:
        return
    print(f"\n## {title}: Qwen3-8B Q4_K_M prefill tok/s, best per round / median of 5 per round (best-of-rounds vs {base})")
    for n in sorted({k[0] for k in r}):
        b = max(x for x, _ in r[(n, base)])
        print(f"N={n}: " + "  ".join(f"{v} best {'/'.join(f'{x:.0f}' for x, _ in r[(n, v)])} med {'/'.join(f'{m:.0f}' for _, m in r[(n, v)])} "
                                      f"({max(x for x, _ in r[(n, v)]) / b - 1:+.1%})" for v in variants if (n, v) in r))
e2e(".", "def", ("def", "mr65", "q6", "all"), "run_e2e.sh, 3 rounds")
e2e("e2e_long", "def", ("def", "mr65", "q6", "all"), "OUT=e2e_long run_e2e.sh, 2 rounds")
e2e("new_q6k1024", "old", ("old", "new"), "run_new.sh with Q6_K from 1024 rows (rejected), 2 rounds")
e2e("new", "old", ("old", "new"), "run_new.sh, final defaults, 2 rounds")
