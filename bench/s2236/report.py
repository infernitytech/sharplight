#!/usr/bin/env python3
"""Report of the #2236 Metal matrix (bench/s2236/run.sh): Sharplight against mlx-lm and llama.cpp on the Mac mini M6.

usage: report.py [results dir] [--md docs/benchmarks/2236.md] [--svg-dir docs/benchmarks/2236] [--heading TEXT]
                 [--notes FILE ...] [--gaps]
The results dir (default bench/results/s2236/Mac-mini) holds pass<k>/ folders. Every cell is the faster of the passes, for every
engine alike; passes.tsv records each pass's geometric mean and how many points it contributed.

Output: one figure per model x bit width x phase (bench/s1292/simple_report.py's bar charts: one chart per context size, bars
grouped by file: the MLX safetensors run by Sharplight and mlx-lm, the GGUF run by Sharplight and llama.cpp), the numbers with
Sharplight's same-file ratio under each figure, the tally, the quality gate (PPL per engine and file) and the memory record
(peak wired memory, pressure level, swap-outs per engine run). --notes appends hand-written Markdown files (the gap analysis).
--gaps prints every cell where Sharplight's best file of the bit width is below 0.95x of the best other engine."""
import argparse
import glob
import html
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "s1292"))
import simple_report as sr  # noqa: E402
import table  # noqa: E402

MODELS = [("qwen17b", "Qwen3-1.7B"), ("qwen4b", "Qwen3-4B"), ("qwen8b", "Qwen3-8B"), ("e4b", "Gemma 4 E4B-it")]
FAMILIES = [("q4", "4-bit"), ("6bit", "6-bit"), ("8bit", "8-bit")]
ENGINES = {"sharplight": "Sharplight", "mlx": "mlx-lm", "llama": "llama.cpp"}
PHASES = [("tg", "Writing the answer", "tokens/sec generated, with N tokens already in the context"),
          ("pp", "Reading the prompt", "tokens/sec of prompt processing for a prompt of N tokens")]
ROW_TITLES = {"mlx-4bit": "MLX 4-bit file", "mlx-6bit": "MLX 6-bit file", "mlx-8bit": "MLX 8-bit file", "q4_k_m": "GGUF Q4_K_M", "q8_0": "GGUF Q8_0"}
GAP = 0.95


def load_manifest():
    rows = {}
    for line in open(os.path.join(HERE, "models.tsv")):
        if line.startswith("#") or not line.strip():
            continue
        model, family, row, fmt, repo, file, engines = line.rstrip("\n").split("\t")
        rows[f"{model}-{row}"] = {"model": model, "family": family, "row": row, "format": fmt, "repo": repo,
                                  "file": "" if file == "-" else file}
    return rows


def load_pass(d):
    """{(name, engine): {metric: (mean, sd)}} and {(name, engine): (status, points, note)} of one pass folder."""
    data, status, _ = table.load([d])
    out = {}
    for (name, eng, _), metrics in data.items():
        out[(name, eng)] = {m: v for m, v in metrics.items() if m != "pp0"}  # Sharplight's depth-0 run: a 1-token prompt
    for f in glob.glob(os.path.join(d, "mlx-metal_*.json")):
        name = os.path.basename(f)[:-5].split("_", 1)[1]
        out[(name, "mlx-metal")] = {k: (v["tok_s_mean"], v.get("tok_s_sd", 0.0)) for k, v in json.load(open(f))["results"].items()}
    return out, {(n, e): v for (n, e, _), v in status.items()}


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else 0.0


def merge(root):
    """Per (name, engine) and point the faster pass (the same rule for every engine): data, status,
    [(name, engine, {pass: geometric mean over the points every pass measured}, points taken per pass)].
    A whole-run choice (bench/s1292/best_pass.py) would keep one pass's disturbed point: on this shared 16 GB machine single
    points of a pass dip by 10-15 % (qwen17b-q8_0 tg16384: 36.3 and 31.7 tok/s in the two passes)."""
    passes = {os.path.basename(d): load_pass(d) for d in sorted(glob.glob(os.path.join(root, "pass*"))) if os.path.isdir(d)}
    data, status, record = {}, {}, []
    keys = sorted({k for d, s in passes.values() for k in list(d) + list(s)})
    for key in keys:
        have = {p: d[key] for p, (d, _) in passes.items() if d.get(key)}
        common = set.intersection(*(set(m) for m in have.values())) if have else set()
        gm = {p: geomean([m[k][0] for k in common]) for p, m in have.items()}
        taken = {}
        merged = {}
        for p, metrics in have.items():
            for k, v in metrics.items():
                if k not in merged or v[0] > merged[k][1][0]:
                    merged[k] = (p, v)
        if merged:
            data[key] = {k: v for k, (_, v) in merged.items()}
            for p, _ in merged.values():
                taken[p] = taken.get(p, 0) + 1
        st = [s[key] for _, (_, s) in passes.items() if key in s]
        if st:
            status[key] = next((x for x in st if x[0] == "ok"), st[0])
        record.append((key[0], key[1], gm, taken))
    return data, status, record


def tsv(path):
    if not os.path.exists(path):
        return []
    return [line.rstrip("\n").split("\t") for line in open(path) if line.strip()]


def bar(engine, values, note=""):
    return {"engine": engine, "eng": engine, "values": values, "files": {}, "reason": "" if values else (note or "no result"),
            "partial": "", "commits": [], "predates": []}


def collect(data, status, manifest, model, family, phase):
    """Groups (one per file of the bit width) with a bar per engine that ran the file, and the context sizes."""
    groups = []
    for name, info in manifest.items():
        if info["model"] != model or info["family"] != family:
            continue
        bars = []
        for eng in ("sharplight-metal", "mlx-metal", "llama-metal"):
            vals = {int(m[2:]): v[0] for m, v in data.get((name, eng), {}).items() if m.startswith(phase)}
            st = status.get((name, eng))
            if vals or st:
                note = ""
                if st and st[0] != "ok":
                    note = ("does not fit 16 GB as BF16" if st[0] == "n/a" else "does not load (unmapped tensors)"
                            if "no canonical mapping" in st[2] else (sr.short_reason(st[2]) if st[2] else st[0]))
                bars.append(bar(eng.split("-")[0], vals, note))
        if bars:
            groups.append({"backend": "metal", "host": "", "bars": bars, "note": "", "name": name,
                           "title": ROW_TITLES.get(info["row"], info["row"]),
                           "sub": info["repo"].split("/")[0] if info["format"] == "mlx" else info["repo"].split("/")[0]})
    # the matrix's points: Sharplight's prefill runs also print a decode rate at 512 tokens, which no other engine measured
    ctxs = sorted({c for g in groups for b in g["bars"] for c in b["values"] if b["engine"] != "sharplight"}) \
        or sorted({c for g in groups for b in g["bars"] for c in b["values"]})
    for g in groups:
        for b in g["bars"]:
            b["values"] = {c: v for c, v in b["values"].items() if c in ctxs}
    return groups, ctxs


def ratio_cells(groups, ctxs):
    """Per group: Sharplight / the other engine on the same file, per context size."""
    out = []
    for g in groups:
        sl = next((b for b in g["bars"] if b["engine"] == "sharplight"), None)
        other = next((b for b in g["bars"] if b["engine"] != "sharplight"), None)
        out.append([sl["values"][c] / other["values"][c] if sl and other and c in sl["values"] and c in other["values"] else None
                    for c in ctxs])
    return out


def md_numbers(groups, ctxs):
    out = ["| File | Engine | " + " | ".join(table.ctx_label(c) for c in ctxs) + " |", "|---|---|" + "---:|" * len(ctxs)]
    for g, ratios in zip(groups, ratio_cells(groups, ctxs)):
        for b in g["bars"]:
            if not b["values"]:
                out.append(f"| {g['title']} | {ENGINES[b['engine']]} | *{b['reason']}* |" + " |" * (len(ctxs) - 1))
                continue
            cells = []
            for c, r in zip(ctxs, ratios):
                if c not in b["values"]:
                    cells.append("")
                    continue
                text = sr.fmt_full(b["values"][c])
                if b["engine"] == "sharplight" and r is not None:
                    text += f" ({r:.2f}x)"
                cells.append(text)
            out.append(f"| {g['title']} | {ENGINES[b['engine']]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def best_cells(groups, ctxs):
    """Per context size: (Sharplight's best value and file, the best other engine's value, engine and file)."""
    out = {}
    for c in ctxs:
        sl = max(((b["values"][c], g["title"]) for g in groups for b in g["bars"] if b["engine"] == "sharplight" and c in b["values"]),
                 default=None)
        ref = max(((b["values"][c], ENGINES[b["engine"]], g["title"]) for g in groups for b in g["bars"]
                   if b["engine"] != "sharplight" and c in b["values"]), default=None)
        if sl and ref:
            out[c] = (sl, ref)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.join(HERE, "..", "results", "s2236", "Mac-mini"))
    ap.add_argument("--md")
    ap.add_argument("--svg-dir")
    ap.add_argument("--heading")
    ap.add_argument("--intro", action="append", default=[])
    ap.add_argument("--notes", action="append", default=[])
    ap.add_argument("--gaps", action="store_true")
    a = ap.parse_args()
    manifest = load_manifest()
    data, status, record = merge(a.root)
    with open(os.path.join(a.root, "passes.tsv"), "w") as f:
        f.write("# name\tengine\tgeometric mean tok/s per pass over the points every pass measured\tpoints taken from each pass\n")
        for name, eng, gm, taken in record:
            f.write(f"{name}\t{eng}\t" + " ".join(f"{p}={v:.2f}" for p, v in sorted(gm.items())) + "\t"
                    + " ".join(f"{p}:{n}" for p, n in sorted(taken.items())) + "\n")

    # simple_report's bar chart with this matrix's engines and groups (a group = one file).
    sr.ENGINES = ENGINES
    sr.COLOURS = {"sharplight": sr.COLOURS["sharplight"], "mlx": sr.COLOURS["vllm"], "llama": sr.COLOURS["llama"]}
    sr.group_title = lambda g: (g["title"], g["sub"])
    sr.PANEL_TITLE = {"tg": "{} tokens of context", "pp": "prompt of {} tokens"}

    charts = []
    for model, mtitle in MODELS:
        for family, ftitle in FAMILIES:
            for key, title, text in PHASES:
                groups, ctxs = collect(data, status, manifest, model, family, key)
                if ctxs:
                    charts.append((model, mtitle, family, ftitle, key, title, text, groups, ctxs))
    if not charts:
        sys.exit(f"no results in {a.root}")

    # Tally: same-file pairs, and Sharplight's best file of the bit width against the best other engine.
    same = {}  # other engine -> [won, total, below 0.95]
    gaps = []
    best_won = best_total = 0
    for model, mtitle, family, ftitle, key, title, text, groups, ctxs in charts:
        for g, ratios in zip(groups, ratio_cells(groups, ctxs)):
            other = next((b["engine"] for b in g["bars"] if b["engine"] != "sharplight"), None)
            for r in ratios:
                if r is not None:
                    t = same.setdefault(other, [0, 0, 0])
                    t[0] += r >= 1
                    t[1] += 1
                    t[2] += r < GAP
        for c, (sl, ref) in best_cells(groups, ctxs).items():
            best_total += 1
            best_won += sl[0] >= ref[0]
            if sl[0] < GAP * ref[0]:
                gaps.append((mtitle, ftitle, f"{key}{c}", sl, ref))
    if a.gaps:
        for mtitle, ftitle, metric, sl, ref in gaps:
            print(f"{mtitle} {ftitle} {metric}: Sharplight {sl[0]:.1f} ({sl[1]}) vs {ref[1]} {ref[0]:.1f} ({ref[2]}) = {sl[0] / ref[0]:.2f}x")

    md = ([f"# {a.heading}", ""] if a.heading else []) + [p + "\n" for p in a.intro]
    md += ["## Tally", ""]
    md += ["| Comparison | Sharplight at or above | below 0.95x |", "|---|---:|---:|"]
    for eng, label in (("mlx", "mlx-lm, same MLX safetensors file"), ("llama", "llama.cpp, same GGUF file")):
        if eng in same:
            w, t, b = same[eng]
            md.append(f"| {label} | {w} of {t} | {b} |")
    md.append(f"| best other engine of the bit width (any file) against Sharplight's best file | {best_won} of {best_total} | {len(gaps)} |")
    md += ["", "A cell is one model, bit width, phase (reading / writing) and context size."
           " The last row is the rule of the gap analysis: Sharplight's fastest file of the bit width against the fastest of"
           " mlx-lm and llama.cpp on theirs.", ""]
    if gaps:
        md += [f"Cells below {GAP}x of the best engine:", "",
               "| Model | Bits | Cell | Sharplight (file) | Best engine (file) | Ratio |", "|---|---|---|---:|---:|---:|"]
        for mtitle, ftitle, metric, sl, ref in gaps:
            md.append(f"| {mtitle} | {ftitle} | {metric} | {sr.fmt_full(sl[0])} ({sl[1]}) | {ref[1]} {sr.fmt_full(ref[0])} ({ref[2]}) | "
                      f"{sl[0] / ref[0]:.2f}x |")
        md.append("")

    current = None
    for model, mtitle, family, ftitle, key, title, text, groups, ctxs in charts:
        if model != current:
            md += [f"## {mtitle}", ""]
            current = model
            repos = [f"`{info['repo']}`" + (f" / `{info['file']}`" if info["file"] else "") for n, info in manifest.items()
                     if info["model"] == model]
            md += ["Checkpoints: " + "; ".join(repos) + ".", ""]
        svg = sr.svg_chart(f"{mtitle}, {ftitle}: {title}", text[0].upper() + text[1:] + ", one chart per context size N."
                           " Apple M6 Mac mini (16 GB), Metal.", groups, ctxs, key)
        svg = svg.replace("Bold value = fastest on its backend.", "Bold value = fastest on the file.")
        if a.svg_dir:
            os.makedirs(a.svg_dir, exist_ok=True)
            with open(os.path.join(a.svg_dir, f"{model}-{family}-{key}.svg"), "w") as f:
                f.write(svg)
            rel = os.path.relpath(os.path.join(a.svg_dir, f"{model}-{family}-{key}.svg"),
                                  os.path.dirname(os.path.abspath(a.md)) if a.md else ".")
            md += [f"![{mtitle} {ftitle}: {title}]({rel})", ""]
        md += ["<details><summary>" + html.escape(f"Numbers: {mtitle} {ftitle}, {title.lower()} ({text}; columns = N; "
                                                  "(x.xx) = Sharplight / the other engine on the same file)")
               + "</summary>", "", md_numbers(groups, ctxs), "", "</details>", ""]

    quality = {(r[0], r[1]): r[2] for r in tsv(os.path.join(a.root, "quality.tsv")) if len(r) >= 3}
    if quality:
        md += ["## Quality gate", "",
               "wikitext-2 perplexity, 4 windows of 2,048 tokens with the second half of each scored (4,092 predictions), every"
               " engine on the file it was timed on. A speed number counts only when the engines of a file agree.", "",
               "| Model | File | Sharplight | mlx-lm | llama.cpp |", "|---|---|---:|---:|---:|"]
        for name, info in manifest.items():
            cells = []
            for eng in ("sharplight-metal", "mlx-metal", "llama-metal"):
                v = quality.get((name, eng), "")
                try:
                    v = f"{float(v):.3f}"
                except ValueError:
                    pass
                cells.append(v)
            if any(cells):
                md.append(f"| {dict(MODELS)[info['model']]} | {ROW_TITLES[info['row']]} | " + " | ".join(cells) + " |")
        md.append("")

    mem = {}  # (name, engine) -> [peak wired, peak compressor, lowest free, level, swapouts, killed]
    for d in sorted(glob.glob(os.path.join(a.root, "pass*"))):
        for r in tsv(os.path.join(d, "mem.tsv")):
            name, eng = r[0].split(" ")[:2]
            m = mem.setdefault((name, eng), [0, 0, 1 << 40, 0, 0, "", []])
            point = " ".join(r[0].split(" ")[2:]) or "all points"
            if int(r[7]) > 0 and point not in m[6]:
                m[6].append(point)
            m[0] = max(m[0], int(r[1]))
            m[1] = max(m[1], int(r[2]))
            m[2] = min(m[2], int(r[3]))
            m[3] = max(m[3], int(r[4]))
            m[4] += int(r[7])
            m[5] = m[5] or (r[10] if len(r) > 10 else "")
    if mem:
        md += ["## Memory", "",
               "Per engine and file over both passes (`mem_guard.py`, 0.25 s samples of the whole machine): peak wired memory, peak"
               " compressor size, the lowest free + inactive memory, the highest memory pressure level (1 normal, 2 warning,"
               " 4 critical) and the pages (16 KiB) swapped out while the engine ran, with the runs they fell into (Sharplight: the"
               " prompt size of the run, which measures ppN and tgN; llama.cpp: the point; mlx-lm: one process for all points).", "",
               "| Model | File | Engine | Peak wired GB | Peak compressor GB | Lowest free GB | Pressure | Swap-outs | Runs with swap-outs |",
               "|---|---|---|---:|---:|---:|---:|---:|---|"]
        for name, info in manifest.items():
            for eng in ("sharplight-metal", "mlx-metal", "llama-metal"):
                if (name, eng) in mem:
                    m = mem[(name, eng)]
                    md.append(f"| {dict(MODELS)[info['model']]} | {ROW_TITLES[info['row']]} | {ENGINES[eng.split('-')[0]]} | "
                              f"{m[0] / 1024:.1f} | {m[1] / 1024:.1f} | {m[2] / 1024:.1f} | {m[3]} | {m[4]:,}"
                              + (" (killed by the guard)" if m[5] else "") + f" | {', '.join(m[6])} |")
        md.append("")

    for path in a.notes:
        md += [open(path).read().rstrip("\n"), ""]
    text = "\n".join(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    elif not a.gaps:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
