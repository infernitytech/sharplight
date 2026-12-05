#!/usr/bin/env python3
"""#1452 serving report: line charts (x = concurrent streams, y = output tok/s, TTFT p50, ITL p99) of the serving matrix that
bench/s1452/run.sh writes, one figure per checkpoint (same-file pairing: Sharplight against vLLM on the safetensors files, against
llama-server on the GGUF), rows = closed loop / Poisson arrivals at 70 % of each engine's own capacity; collapsed number tables,
the 8K-prompt cells, the text check and the gap list (cells below 0.95x of the best other engine in throughput, or above 1.5x in
TTFT p50 / ITL p99).

usage: report.py <results dir> [--md docs/benchmarks/1452.md --svg-dir docs/benchmarks/1452] [--gaps-json gaps.json]
Without --md the Markdown goes to stdout. An existing --md file with <!-- report:begin --> / <!-- report:end --> keeps
its text outside the markers (the hand-written setup and findings of docs/benchmarks/1452.md).
"""
import argparse, glob, json, math, os, re, subprocess, sys

CONCS = [1, 4, 16, 64]
MODELS = [("qwen27b", "Qwen3.8-27B (dense)"), ("e4b", "Gemma 4 E4B-it")]
ROWS = [("fp8", "FP8 (safetensors)"), ("nvfp4", "NVFP4 (safetensors)"), ("w4a16", "4-bit AWQ / W4A16 (safetensors)"),
        ("q4_k_m", "Q4_K_M (GGUF)")]
# config -> (legend name, colour, dash, marker, backend). Colours of #1392 (engine) plus purple for Sharplight's latency-bound row.
CONFIGS = {
    "sharplight-cuda": ("Sharplight CUDA", "#257de0", None, "circle", "cuda"),
    "sharplight-cuda-itl20": ("Sharplight CUDA, --max-itl-ms 20", "#8e44ad", "2 4", "ring", "cuda"),
    "vllm": ("vLLM CUDA", "#00b894", None, "diamond", "cuda"),
    "llama-cuda": ("llama-server CUDA", "#f47230", None, "square", "cuda"),
    "llama-cuda-nocache": ("llama-server CUDA, --cache-ram 0", "#9c4a1a", "2 4", "square", "cuda"),
    "sharplight-vulkan": ("Sharplight Vulkan", "#257de0", "7 4", "circle", "vulkan"),
    "llama-vulkan": ("llama-server Vulkan", "#f47230", "7 4", "square", "vulkan"),
}
SHAPES = [("closed", "Closed loop (every stream sends its next request at once)"),
          ("poisson", "Poisson arrivals at 70 % of the engine's own closed-loop capacity")]
METRICS = [("agg_tok_s", "Output tokens/sec (higher is better)", False),
           ("ttft_p50_ms", "Time to first token p50, ms (lower is better)", True),
           ("itl_p99_ms", "Inter-token latency p99, ms (lower is better)", True)]
THROUGHPUT_GAP, LATENCY_GAP = 0.95, 1.5
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(d):
    data = {}  # (model-row, config, phase, conc) -> json
    for f in glob.glob(os.path.join(d, "*.json")):
        m = re.match(r"(.+?)\.([a-z0-9-]+)\.(closed|poisson|long)_c(\d+)\.json$", os.path.basename(f))
        if m:
            data[(m[1], m[2], m[3], int(m[4]))] = json.load(open(f))
    checks = {}
    for f in glob.glob(os.path.join(d, "*.textcheck.json")):
        m = re.match(r"(.+?)\.([a-z0-9-]+)\.textcheck\.json$", os.path.basename(f))
        if m:
            checks[(m[1], m[2])] = (json.load(open(f)), os.path.exists(f[:-5] + ".FAIL"))
    commits = {}
    for f in glob.glob(os.path.join(d, "*.commit")):
        m = re.match(r"(.+?)\.([a-z0-9-]+)\.commit$", os.path.basename(f))
        if m:
            w = open(f).read().strip().lstrip("# ").split(" ")
            commits[(m[1], m[2])] = f"`{engine_commit(w[0])}`" if m[2].startswith("sharplight") else " ".join(w[:2])
    return data, checks, commits


def engine_commit(c):
    """The main commit the run's engine came from: the merge base of the recorded checkout commit with origin/main (runs of a
    bench-only issue branch record the branch head; its src/ is main's)."""
    try:
        out = subprocess.run(["git", "merge-base", c, "origin/main"], capture_output=True, text=True,
                             cwd=os.path.dirname(os.path.abspath(__file__)), check=True).stdout.strip()
        return out[:9] or c
    except (OSError, subprocess.CalledProcessError):
        return c


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def configs_of(data, mr):
    return [c for c in CONFIGS if any(k[0] == mr and k[1] == c for k in data)]


def competitors(cfg, cfgs):
    """The other engines on the same backend (same file): Sharplight rows are judged against these."""
    b = CONFIGS[cfg][4]
    return [c for c in cfgs if not c.startswith("sharplight") and CONFIGS[c][4] == b]


def val(data, mr, cfg, phase, n, key):
    j = data.get((mr, cfg, phase, n))
    # a cell counts when at most 2 % of its requests failed (vLLM returns an occasional empty stream on Gemma 4 E4B: "no tokens")
    return None if j is None or j.get("errors", 0) > 0.02 * j.get("requests", 1) else j.get(key)


# --- SVG -----------------------------------------------------------------------------------------------------------------
def nice_ticks(lo, hi, log):
    if log:
        ticks, e = [], math.floor(math.log10(lo))
        while 10 ** e <= hi * 1.0001:
            for m in (1, 2, 5):
                t = m * 10 ** e
                if lo / 1.0001 <= t <= hi * 1.0001:
                    ticks.append(t)
            e += 1
        return ticks or [lo, hi]
    raw = hi / 4
    p = 10 ** math.floor(math.log10(raw)); step = min((s * p for s in (1, 2, 2.5, 5, 10) if s * p >= raw), default=raw)
    return [i * step for i in range(int(hi / step) + 2) if i * step <= hi * 1.0001 + step * 0.5]


def tick_label(v):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def marker(shape, x, y, colour):
    ring = 'stroke="#ffffff" stroke-width="1.5"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}" {ring}/>'
    if shape == "ring":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#ffffff" stroke="{colour}" stroke-width="2"/>'
    if shape == "square":
        return f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{colour}" {ring}/>'
    return f'<path d="M{x:.1f} {y - 5.5:.1f}L{x + 5.5:.1f} {y:.1f}L{x:.1f} {y + 5.5:.1f}L{x - 5.5:.1f} {y:.1f}Z" fill="{colour}" {ring}/>'


def svg_figure(title, subtitle, data, mr, cfgs):
    pw, ph, left, gap_x, top, gap_y = 300, 190, 62, 70, 118, 92
    W = left + 3 * pw + 2 * gap_x + 24
    # Legend entries wrap onto further rows (20 px each) when they don't fit the width; the panels move down with them.
    legend, lx, ly = [], 16, 66
    for c in cfgs:
        w = 44 + 7 * len(CONFIGS[c][0])
        if lx > 16 and lx + w - 16 > W - 16:
            lx, ly = 16, ly + 20
        legend.append((c, lx, ly))
        lx += w
    top += ly - 66
    H = top + 2 * ph + gap_y + 52
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="12">',
         f"<title>{title}</title>", f'<rect width="{W}" height="{H}" rx="8" fill="#ffffff" stroke="#d8d8d8"/>',
         f'<text x="16" y="24" font-size="15" font-weight="700" fill="{INK}">{title}</text>',
         f'<text x="16" y="43" fill="{MUTED}">{subtitle}</text>']
    for c, lx, ly in legend:
        name, col, dash, mk, _ = CONFIGS[c]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 28}" y2="{ly}" stroke="{col}" stroke-width="2"{d}/>{marker(mk, lx + 14, ly, col)}'
                 f'<text x="{lx + 34}" y="{ly + 4}" fill="{INK}">{name}</text>')
    for si, (shape, shape_title) in enumerate(SHAPES):
        y0 = top + si * (ph + gap_y)
        o.append(f'<text x="16" y="{y0 - 22}" font-size="13" font-weight="600" fill="{INK}">{shape_title}</text>')
        for mi, (key, mtitle, log) in enumerate(METRICS):
            x0 = left + mi * (pw + gap_x)
            o.append(f'<text x="{x0}" y="{y0 - 6}" fill="{MUTED}">{mtitle}</text>')
            vals = [v for c in cfgs for n in CONCS for v in [val(data, mr, c, shape, n, key)] if v and v > 0]
            if not vals:
                o.append(f'<text x="{x0 + 10}" y="{y0 + ph / 2}" fill="{MUTED}">not measured</text>')
                continue
            if log:
                lo, hi = 10 ** math.floor(math.log10(min(vals))), max(vals) * 1.15
                ys = lambda v: y0 + ph - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * ph
            else:
                lo, hi = 0, max(vals) * 1.1
                ys = lambda v: y0 + ph - v / hi * ph
            for t in nice_ticks(max(lo, 1e-9) if log else 0, hi, log):
                y = ys(t) if (not log or t > 0) else y0 + ph
                o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="{GRID}"/>'
                         f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" fill="{MUTED}">{tick_label(t)}</text>')
            o.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="#999999"/>')
            xs = lambda i: x0 + 18 + i * (pw - 36) / (len(CONCS) - 1)
            for i, n in enumerate(CONCS):
                o.append(f'<text x="{xs(i):.1f}" y="{y0 + ph + 16}" text-anchor="middle" fill="{MUTED}">{n}</text>')
            o.append(f'<text x="{x0 + pw / 2}" y="{y0 + ph + 32}" text-anchor="middle" fill="{MUTED}">concurrent streams</text>')
            for c in cfgs:
                name, col, dash, mk, _ = CONFIGS[c]
                pts = [(xs(i), ys(v), n, v) for i, n in enumerate(CONCS) for v in [val(data, mr, c, shape, n, key)] if v and v > 0]
                if len(pts) > 1:
                    d = f' stroke-dasharray="{dash}"' if dash else ""
                    o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)}" fill="none" stroke="{col}" '
                             f'stroke-width="2" stroke-linejoin="round"{d}/>')
                for x, y, n, v in pts:
                    o.append(f'<g><title>{name}, {n} streams: {fmt(v)}</title>{marker(mk, x, y, col)}</g>')
    o.append("</svg>")
    return "\n".join(o)


# --- tables and gaps --------------------------------------------------------------------------------------------------
def numbers_table(data, mr, cfgs, phase, commits):
    h = "| Engine | Streams | Output tok/s | TTFT p50 / p95 ms | ITL p50 / p99 ms | Requests / s offered | TTFT p50 from the send, ms | Measured at |\n|---|---:|---:|---|---|---:|---:|---|\n"
    rows = []
    for c in cfgs:
        for n in CONCS:
            j = data.get((mr, c, phase, n))
            if j is None:
                continue
            err = f" ({j['errors']} errors)" if j.get("errors") else ""
            rate = f"{j['rate']:.2f}" if j.get("rate") else "-"
            rows.append(f"| {CONFIGS[c][0]} | {n} | {fmt(j['agg_tok_s'])}{err} | {fmt(j['ttft_p50_ms'])} / {fmt(j['ttft_p95_ms'])} | "
                        f"{fmt(j['itl_p50_ms'])} / {fmt(j['itl_p99_ms'])} | {rate} | {fmt(j.get('send_ttft_p50_ms'))} | {commits.get((mr, c), '')} |")
    return h + "\n".join(rows) + "\n"


def gaps(data, labels):
    """Sharplight default rows (and the --max-itl-ms 20 row, marked) against the best other engine of the same file and backend."""
    out = []
    for mr in labels:
        cfgs = configs_of(data, mr)
        for c in cfgs:
            if not c.startswith("sharplight"):
                continue
            comp = competitors(c, cfgs)
            if not comp:
                continue
            cells = [(p, n) for p in ("closed", "poisson") for n in CONCS] + [("long", 16)]
            for phase, n in cells:
                for key, worse, limit in (("agg_tok_s", "lower", THROUGHPUT_GAP), ("ttft_p50_ms", "higher", LATENCY_GAP),
                                          ("itl_p99_ms", "higher", LATENCY_GAP)):
                    if key == "agg_tok_s" and phase == "poisson":
                        continue  # offered load = 70 % of each engine's own capacity: throughput follows the rate
                    s = val(data, mr, c, phase, n, key)
                    vs = [(val(data, mr, x, phase, n, key), x) for x in comp]
                    vs = [(v, x) for v, x in vs if v]
                    if not s or not vs:
                        continue
                    best, bx = max(vs) if worse == "lower" else min(vs)
                    r = s / best
                    bad = r < limit if worse == "lower" else r > limit
                    out.append({"label": mr, "config": c, "phase": phase, "streams": n, "metric": key, "sharplight": s,
                                "best": best, "best_engine": bx, "ratio": r, "gap": bad})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--md"); ap.add_argument("--svg-dir"); ap.add_argument("--gaps-json")
    ap.add_argument("--title-date", default="")
    a = ap.parse_args()
    data, checks, commits = load(a.results)
    labels = [f"{m}-{r}" for m, _ in MODELS for r, _ in ROWS if any(k[0] == f"{m}-{r}" for k in data)]
    g = gaps(data, labels)
    if a.gaps_json:
        json.dump(g, open(a.gaps_json, "w"), indent=1)
    svg_rel = os.path.relpath(a.svg_dir, os.path.dirname(a.md)) if a.md and a.svg_dir else a.svg_dir
    md = []
    dflt = [x for x in g if x["config"] in ("sharplight-cuda", "sharplight-vulkan")]
    thr = [x for x in dflt if x["metric"] == "agg_tok_s"]
    lat = [x for x in dflt if x["metric"] != "agg_tok_s"]
    md.append(f"Sharplight (defaults) at or above 0.95x of the best other engine in **{sum(not x['gap'] for x in thr)} of {len(thr)}** "
              f"throughput cells (closed loop and 8K prompts) and within 1.5x in **{sum(not x['gap'] for x in lat)} of {len(lat)}** "
              f"TTFT p50 / ITL p99 cells (closed loop, Poisson, 8K prompts).\n")
    for m, mname in MODELS:
        for r, rname in ROWS:
            mr = f"{m}-{r}"
            if mr not in labels:
                continue
            cfgs = configs_of(data, mr)
            title = f"{mname}, {rname}: many requests at once"
            md.append(f"### {mname}, {rname}\n")
            if a.svg_dir:
                os.makedirs(a.svg_dir, exist_ok=True)
                open(os.path.join(a.svg_dir, f"{mr}.svg"), "w").write(svg_figure(
                    title, "~1K-token prompts, 256-token answers, greedy; x = requests in flight. Latency axes are logarithmic.", data, mr, cfgs))
                md.append(f"![{title}]({svg_rel}/{mr}.svg)\n")
            for shape, stitle in SHAPES:
                md.append(f"<details><summary>Numbers: {stitle}</summary>\n\n{numbers_table(data, mr, cfgs, shape, commits)}\n</details>\n")
    # 8K prompts
    md.append("### 8K-token prompts at 16 streams (closed loop)\n")
    md.append("| File | Engine | Output tok/s | TTFT p50 / p95 ms | ITL p50 / p99 ms |\n|---|---|---:|---|---|")
    for mr in labels:
        for c in configs_of(data, mr):
            j = data.get((mr, c, "long", 16))
            if j:
                md.append(f"| {mr} | {CONFIGS[c][0]} | {fmt(j['agg_tok_s'])} | {fmt(j['ttft_p50_ms'])} / {fmt(j['ttft_p95_ms'])} | "
                          f"{fmt(j['itl_p50_ms'])} / {fmt(j['itl_p99_ms'])} |")
    md.append("")
    # text check
    md.append("### Answer identity (bench/textcheck.py: batched greedy texts of waves of 16 and 64 against single-request texts)\n")
    md.append("| File | Engine | Result | Texts equal to the single-request text | Parted within the first 3 words (near ties) |\n|---|---|---|---:|---:|")
    for mr in labels:
        for c in configs_of(data, mr):
            if (mr, c) not in checks:
                md.append(f"| {mr} | {CONFIGS[c][0]} | not run | | |")
                continue
            j, fail = checks[(mr, c)]
            waves = j.get("waves", [])
            same = sum(w.get("identical", 0) for w in waves); tot = sum(w.get("requests", 0) for w in waves)
            early = sum(w.get("early", 0) for w in waves)
            md.append(f"| {mr} | {CONFIGS[c][0]} | {'**garbage found**' if fail else 'clean'} | {same} of {tot} | {early} |")
    md.append("")
    md.append("### Cells outside the targets (Sharplight / best other engine of the same file and backend)\n")
    md.append("Throughput below 0.95x, or TTFT p50 / ITL p99 above 1.5x. Poisson throughput is not judged: each engine gets 70 % of its own capacity.\n")
    names = {"agg_tok_s": "output tok/s", "ttft_p50_ms": "TTFT p50 ms", "itl_p99_ms": "ITL p99 ms"}
    for which, keep in (("Sharplight with its defaults", lambda c: not c.endswith("-itl20")),
                        ("Sharplight with --max-itl-ms 20", lambda c: c.endswith("-itl20"))):
        rows = [x for x in g if x["gap"] and keep(x["config"])]
        md.append(f"**{which}**: {len(rows)} cells outside the targets.\n")
        if not rows:
            continue
        md.append("| File | Sharplight row | Traffic | Streams | Metric | Sharplight | Best other | Ratio |\n|---|---|---|---:|---|---:|---:|---:|")
        for x in rows:
            md.append(f"| {x['label']} | {CONFIGS[x['config']][0]} | {x['phase']} | {x['streams']} | {names[x['metric']]} | {fmt(x['sharplight'])} | "
                      f"{fmt(x['best'])} ({CONFIGS[x['best_engine']][0]}) | **{x['ratio']:.2f}** |")
        md.append("")
    text = "\n".join(md)
    if a.md:
        # A hand-written document keeps its text: only the part between the markers is replaced.
        begin, end = "<!-- report:begin -->", "<!-- report:end -->"
        old = open(a.md).read() if os.path.exists(a.md) else ""
        if begin in old and end in old:
            text = old[:old.index(begin) + len(begin)] + "\n" + text + "\n" + old[old.index(end):]
        open(a.md, "w").write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
