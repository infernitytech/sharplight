#!/usr/bin/env python3
"""Tables of docs/benchmarks/1025.md (the §234 tables on an RTX 4090) from bench/s234_gate.sh output.
usage: s1025_summarize.py gap <gap dir> [<gap dir> ...]     prefill / decode, one value per run, ratio of the means (lowest-highest)
       s1025_summarize.py serve <serve dir> [...]            tok/s per round, medians of TTFT / ITL, ratio of the median tok/s
Model names come from the files (sl_<name>.txt / vllm_<name>.json; serve_<engine>_<name>_c<N>_r<R>.json)."""
import glob, json, os, re, statistics, sys

mode, dirs = sys.argv[1], sys.argv[2:]


def sl_gap(path):
    pp, tg = {}, {}
    for l in open(path):
        x = re.match(r"\[N=(\d+)\] .*decode: best [\d.]+, median ([\d.]+).*prefill median of 5: [\d.]+ ms = ([\d.]+) tok/s", l)
        if x:
            pp[int(x.group(1))] = float(x.group(3)); tg[int(x.group(1))] = float(x.group(2))
    # columns: pp512 pp2048 pp8192, decode short (after 512), decode at 8192
    return [pp.get(512), pp.get(2048), pp.get(8192), tg.get(512), tg.get(8192)]


def vllm_gap(path):
    r = json.load(open(path))["results"]
    g = lambda k: r[k]["tok_s_median"] if k in r else None
    return [g("pp512"), g("pp2048"), g("pp8192"), g("tg128@d16"), g("tg128@d8192")]


def fmt(v):
    return "-" if v is None else (f"{v:,.0f}" if v >= 1000 else f"{v:.1f}")


def ratio(a, b):
    a = [x for x in a if x]; b = [x for x in b if x]
    if not a or not b: return "-"
    m = statistics.mean(a) / statistics.mean(b); lo, hi = min(a) / max(b), max(a) / min(b)
    return f"**{m:.2f}x**" + (f" ({lo:.2f}-{hi:.2f})" if len(a) > 1 or len(b) > 1 else "")


if mode == "gap":
    names = sorted({os.path.basename(p)[3:-4] for d in dirs for p in glob.glob(f"{d}/sl_*.txt")} |
                   {os.path.basename(p)[5:-5] for d in dirs for p in glob.glob(f"{d}/vllm_*.json")})
    print("| | pp512 | pp2048 | pp8192 | decode, short | decode at 8,192 |\n|---|---:|---:|---:|---:|---:|")
    for n in names:
        S = [sl_gap(f"{d}/sl_{n}.txt") for d in dirs if os.path.exists(f"{d}/sl_{n}.txt")]
        V = [vllm_gap(f"{d}/vllm_{n}.json") for d in dirs if os.path.exists(f"{d}/vllm_{n}.json")]
        print(f"| {n}, Sharplight | " + " | ".join(", ".join(fmt(s[i]) for s in S) for i in range(5)) + " |")
        print("| vLLM | " + " | ".join(", ".join(fmt(v[i]) for v in V) for i in range(5)) + " |")
        print("| ratio | " + " | ".join(ratio([s[i] for s in S], [v[i] for v in V]) for i in range(5)) + " |")
else:
    rows = {}
    for d in dirs:
        for p in glob.glob(f"{d}/serve_*_c*_r*.json"):
            m = re.match(r"serve_(sharplight|vllm)_(.+)_c(\d+)_r(\d+)\.json$", os.path.basename(p))
            if m: rows.setdefault((m.group(2), int(m.group(3)), m.group(1)), []).append(json.load(open(p)))
    print("| | streams | tok/s per round | TTFT p50 / p95 | ITL mean | p50 | p95 | p99 | errors | tok/s ratio |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    med = lambda rs, k: statistics.median(r[k] for r in rs)
    for (n, c) in sorted({(k[0], k[1]) for k in rows}):
        s, v = rows.get((n, c, "sharplight"), []), rows.get((n, c, "vllm"), [])
        for e, rs in (("sharplight", s), ("vllm", v)):
            if not rs: continue
            lab = f"{n}, Sharplight" if e == "sharplight" else "vLLM"
            r = "-"
            if e == "sharplight" and s and v:
                a, b = [x["agg_tok_s"] for x in s], [x["agg_tok_s"] for x in v]
                r = f"**{statistics.median(a) / statistics.median(b):.2f}x** ({min(a) / max(b):.2f}-{max(a) / min(b):.2f})"
            print(f"| {lab} | {c} | {', '.join(f'{x['agg_tok_s']:.0f}' for x in rs)} | {med(rs, 'ttft_p50_ms'):.0f} / {med(rs, 'ttft_p95_ms'):.0f} | "
                  f"{med(rs, 'itl_mean_ms'):.2f} | {med(rs, 'itl_p50_ms'):.1f} | {med(rs, 'itl_p95_ms'):.1f} | {med(rs, 'itl_p99_ms'):.1f} | "
                  f"{sum(x['errors'] for x in rs)} | {r} |")
