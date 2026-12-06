#!/usr/bin/env python3
"""#1491 report: images/s of Sharplight, ONNX Runtime and TensorRT on the vision transformer matrix (matrix.py / best_pass.py results).
usage: report.py [results dir ...] [--md docs/benchmarks/1491.md] [--svg-dir docs/benchmarks/1491] [--html report.html] [--date TEXT]
One chart per model x precision (bench/s1292/simple_report.svg_line_chart): images/s (y) over the batch size (x), a GPU panel (Sharplight
CUDA / Vulkan, ORT CUDA EP / TensorRT EP, TensorRT) and a CPU panel (Sharplight CPU, ORT CPU EP), fixed engine colours
(simple_report.ENGINE_COLOURS); a cell that failed the quality gate is an x on the baseline, never a point. Under each chart the numbers
(images/s, median / p90 ms, load or engine build time) in a collapsed <details> table; per model the tally "Sharplight fastest in N of
M"; a gap table (Sharplight below 0.95x of the fastest engine of its device class) and the build / load times.
Several result folders (one per host: fedora-blackwell's CUDA / Vulkan / CPU, #1493's Mac mini with Metal / CoreML / arm64 CPU) are
merged; each host's engines have their own ids, the Mac's panels (dotted Metal lines) go under the first host's, and every device class
gets its own comparison in the tally.
--md rewrites only the part between "<!-- report -->" and "<!-- /report -->" when the file has them (hand-written findings stay)."""
import argparse
import glob
import html
import json
import math
import os
import re
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "s1292"))
import common  # noqa: E402
import simple_report as sr  # noqa: E402

# engine id -> (engine family, label, dash, device class)
SERIES = {
    "sharplight-cuda": ("sharplight", "Sharplight CUDA", "cuda", "gpu"),
    "sharplight-vulkan": ("sharplight", "Sharplight Vulkan", "vulkan", "gpu"),
    "ort-cuda": ("ort", "ORT CUDA EP", "cuda", "gpu"),
    "ort-trt": ("ort", "ORT TensorRT EP", "trt-ep", "gpu"),
    "tensorrt": ("tensorrt", "TensorRT", "cuda", "gpu"),
    "sharplight-cpu": ("sharplight", "Sharplight CPU", "cpu", "cpu"),
    "ort-cpu": ("ort", "ORT CPU EP", "cpu", "cpu"),
    "sharplight-metal": ("sharplight", "Sharplight Metal", "metal", "mac-gpu"),
    "ort-coreml": ("ort", "ORT CoreML EP", "metal", "mac-gpu"),
    "sharplight-cpu-arm64": ("sharplight", "Sharplight CPU (M6)", "cpu", "mac-cpu"),
    "ort-cpu-arm64": ("ort", "ORT CPU EP (M6)", "cpu", "mac-cpu"),
}
# engines written as n/a rows only (matrix.py): label of their table row
NA_ROWS = {"ort-vulkan": "ORT Vulkan", "tensorrt-mac": "TensorRT (Mac)"}
LEGEND = [("sharplight", "Sharplight"), ("ort", "ONNX Runtime"), ("tensorrt", "TensorRT")]
PRECISION_TITLES = {"fp32": "fp32", "fp16": "fp16", "int8-qdq": "int8, static QDQ (calibrated)", "int8-dyn": "int8, dynamic (Hub file)"}
PRECISION_FILES = {"fp32": "the fp32 file", "fp16": "the fp16 file (TensorRT and the TensorRT EP: the fp32 file with their fp16 switch)",
                   "int8-qdq": "the QDQ file made by prepare.py", "int8-dyn": "the Hub's dynamic int8 file (MatMulInteger)"}
CLASSES = {"gpu": "GPU (RTX PRO 6000)", "cpu": "CPU (Ryzen 9 9950X)", "mac-gpu": "Mac mini GPU (Apple M6, Metal / CoreML)",
           "mac-cpu": "Mac mini CPU (Apple M6, arm64)"}
# what Sharplight is compared with per device class (tally text)
RIVALS = {"gpu": "Sharplight's faster GPU backend against the fastest of ORT CUDA EP / ORT TensorRT EP / TensorRT",
          "cpu": "Sharplight CPU against ORT CPU EP", "mac-gpu": "on the Mac mini Sharplight Metal against ORT CoreML EP",
          "mac-cpu": "Sharplight CPU (arm64) against ORT CPU EP (arm64)"}
GAP = 0.95


def load_all(dirs):
    cells = {}
    for d in dirs:
        cells.update(load(d))
    return cells


def load(d):
    cells = {}
    with open(os.path.join(d, "status.tsv")) as f:
        for ln in f:
            if ln.startswith("model\t") or not ln.strip():
                continue
            r = ln.rstrip("\n").split("\t")
            r += [""] * (9 - len(r))
            cell = {"model": r[0], "precision": r[1], "engine": r[2], "batch": int(r[3]), "status": r[4],
                    "ips": float(r[5]) if r[5] else None, "med": float(r[6]) if r[6] else None, "p90": float(r[7]) if r[7] else None,
                    "note": r[8]}
            j = os.path.join(d, "cells", f"{r[2]}_{r[0]}-{r[1]}_b{r[3]}.json")
            if os.path.exists(j):
                with open(j) as fh:
                    cell["json"] = json.load(fh)
            cells[(r[0], r[1], r[2], int(r[3]))] = cell
    return cells


def short_note(c):
    n = c["note"] or c["status"]
    if c["status"] == "failed":
        m = re.search(r"cosine ([-0-9.]+)", n)
        return f"failed quality gate (cosine {m.group(1)})" if m else "failed quality gate"
    if c["status"] == "n/a":
        return "n/a: " + n
    return n.split(":")[0][:80]


def ok(c):
    return c is not None and c["status"] in ("ok", "disturbed") and c["ips"]


def series_of(cells, model, precision, engine):
    fam, label, dash, _ = SERIES[engine]
    s = {"label": label, "engine": fam, "dash": dash, "values": {}, "failed": {}, "tip": {}}
    for b in common.BATCHES:
        c = cells.get((model, precision, engine, b))
        if ok(c):
            s["values"][b] = c["ips"]
            s["tip"][b] = f" (median {c['med']:.2f} ms, p90 {c['p90']:.2f} ms)"
        elif c is not None and c["status"] in ("failed", "fail"):
            s["failed"][b] = short_note(c)
    return s


def chart(cells, model, precision):
    panels = []
    for cls in CLASSES:
        series = [series_of(cells, model, precision, e) for e, v in SERIES.items() if v[3] == cls]
        series = [s for s in series if s["values"] or s["failed"]]
        if series:
            panels.append({"title": CLASSES[cls], "series": series})
    return panels


def tally(cells, model=None):
    """(Sharplight fastest, comparisons, gaps): per model x precision x batch x device class, Sharplight's best backend against the
    fastest other engine; a Sharplight cell that failed the gate counts as not fastest; gaps = Sharplight < GAP x the fastest."""
    won = total = 0
    gaps = []
    for (m, p) in sorted({(k[0], k[1]) for k in cells}):
        if model and m != model:
            continue
        for b in common.BATCHES:
            for cls in CLASSES:
                engines = [e for e, v in SERIES.items() if v[3] == cls]
                sl = [cells.get((m, p, e, b)) for e in engines if e.startswith("sharplight")]
                other = [(cells.get((m, p, e, b)), e) for e in engines if not e.startswith("sharplight")]
                other = [(c, e) for c, e in other if ok(c)]
                sl_ok = [c for c in sl if ok(c)]
                if not other or not any(c is not None and c["status"] != "n/a" for c in sl):
                    continue
                best_other, best_eng = max(other, key=lambda t: t[0]["ips"])
                total += 1
                best_sl = max(sl_ok, key=lambda c: c["ips"]) if sl_ok else None
                if best_sl and best_sl["ips"] > best_other["ips"]:
                    won += 1
                ratio = best_sl["ips"] / best_other["ips"] if best_sl else 0.0
                if ratio < GAP:
                    gaps.append({"model": m, "precision": p, "batch": b, "class": cls, "ratio": ratio,
                                 "sl": SERIES[best_sl["engine"]][1] if best_sl else "Sharplight: " + "; ".join(
                                     short_note(c) for c in sl if c is not None and c["status"] != "n/a"),
                                 "best": SERIES[best_eng][1], "sl_ips": best_sl["ips"] if best_sl else None, "best_ips": best_other["ips"]})
    return won, total, gaps


def md_table(cells, model, precision):
    out = ["| Engine · backend | " + " | ".join(f"batch {b}" for b in common.BATCHES) + " | load / build |",
           "|---|" + "---:|" * len(common.BATCHES) + "---:|"]
    for e, (fam, label, _, _) in SERIES.items():
        row = [cells.get((model, precision, e, b)) for b in common.BATCHES]
        if all(c is None for c in row):
            continue
        texts = []
        for c in row:
            if c is None:
                texts.append("")
            elif ok(c):
                texts.append(f"**{sr.fmt_full(c['ips'])}** img/s<br>{c['med']:.2f} / {c['p90']:.2f} ms"
                             + (" (disturbed)" if c["status"] == "disturbed" else ""))
            else:
                texts.append(f"*{html.escape(short_note(c))}*")
        build = [c["json"].get("buildS", c["json"].get("loadS")) for c in row if c and c.get("json")]
        build = [x for x in build if x is not None]
        bt = f"{min(build):.1f}-{max(build):.1f} s" if build else ""
        cov = [c["json"] for c in row if c and c.get("json") and c["json"].get("graphNodes")]
        if cov:  # CoreML EP: share of the graph CoreML took (the rest runs on the CPU EP)
            j = cov[-1]
            bt += f"<br>CoreML: {j['coremlNodes']} of {j['graphNodes']} nodes, {j['coremlPartitions']} partition" + \
                ("s" if j["coremlPartitions"] != 1 else "")
        out.append(f"| {label} | " + " | ".join(texts) + f" | {bt} |")
    hosts = {SERIES[k[2]][3] for k in cells if k[0] == model and k[1] == precision and k[2] in SERIES}
    for e, label in NA_ROWS.items():
        c = next((cells.get((model, precision, e, b)) for b in common.BATCHES if (model, precision, e, b) in cells), None)
        if c is not None or (e == "ort-vulkan" and hosts & {"gpu", "cpu"}):
            out.append(f"| {label} | *n/a: {html.escape(c['note'] if c else 'ONNX Runtime has no Vulkan EP')}* |  |  |  |")
    return "\n".join(out)


BUILD_COLUMNS = [("tensorrt", "buildS", "TensorRT build"), ("ort-trt", "buildS", "ORT TensorRT EP build"),
                 ("sharplight-cuda", "loadS", "Sharplight CUDA load"), ("ort-cuda", "loadS", "ORT CUDA EP load"),
                 ("sharplight-metal", "loadS", "Sharplight Metal load"), ("ort-coreml", "loadS", "ORT CoreML EP load (incl. CoreML compile)")]


def build_times(cells):
    """Markdown lines: TensorRT engine build vs Sharplight load (import + compile) vs ORT CUDA session (and on the Mac: Sharplight Metal
    vs ORT CoreML EP session), per model and precision; only the columns of engines in the results."""
    cols = [c for c in BUILD_COLUMNS if any(k[2] == c[0] for k in cells)]
    out = ["| Model | Precision | " + " | ".join(c[2] for c in cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for m in common.models():
        for p in common.PRECISIONS:
            vals = []
            for e, key, _ in cols:
                xs = [cells[(m, p, e, b)]["json"].get(key) for b in common.BATCHES
                      if (m, p, e, b) in cells and cells[(m, p, e, b)].get("json") and cells[(m, p, e, b)]["json"].get(key) is not None]
                vals.append(f"{min(xs):.1f}-{max(xs):.1f} s" if xs else "n/a")
            out.append(f"| {MODEL_TITLES.get(m, m)} | {p} | " + " | ".join(vals) + " |")
    return "\n".join(out)


MODEL_TITLES = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="*", default=[os.path.join(HERE, "..", "results", "s1491", socket.gethostname().split(".")[0])])
    ap.add_argument("--md")
    ap.add_argument("--svg-dir")
    ap.add_argument("--html")
    ap.add_argument("--date", default="")
    a = ap.parse_args()
    cells = load_all(a.dir)
    for r in common.manifest():
        MODEL_TITLES[r["model"]] = r["title"]
    models = [m for m in common.models() if any(k[0] == m for k in cells)]
    md = []
    won, total, gaps = tally(cells)
    classes = [c for c in CLASSES if any(k[2] in SERIES and SERIES[k[2]][3] == c for k in cells)]
    md += [f"Sharplight is the fastest engine in **{won} of {total}** comparisons (model x precision x batch x device class: "
           + ", ".join(RIVALS[c] for c in classes) + "; a cell that failed the quality gate is never the fastest)."
           + (f" Measured {a.date}." if a.date else ""), ""]
    if len(classes) > 2:
        md += ["| Device class | Sharplight fastest | Below 0.95x |", "|---|---:|---:|"]
        for c in classes:
            w_, t_, g_ = tally({k: v for k, v in cells.items() if k[2] not in SERIES or SERIES[k[2]][3] == c})
            md.append(f"| {CLASSES[c]} | {w_} of {t_} | {len(g_)} |")
        md.append("")
    svgs = []
    for m in models:
        w, t, _ = tally(cells, m)
        md += [f"### {MODEL_TITLES[m]}", "", f"Sharplight fastest in {w} of {t}.", ""]
        for p in common.PRECISIONS:
            panels = chart(cells, m, p)
            if not panels:
                continue
            title = f"{MODEL_TITLES[m]}, {PRECISION_TITLES[p]}: images/s"
            svg = sr.svg_line_chart(title, f"Images per second (higher is better) over the batch size; every engine runs {PRECISION_FILES[p]}.",
                                    panels, list(common.BATCHES), "batch size", "images/s", LEGEND,
                                    note="x on the baseline = the cell failed the quality gate (cosine / top-1 vs ORT CPU fp32) and has no speed."
                                    + (" Dotted: Metal / CoreML on the Mac mini (Apple M6)." if any(
                                        pn["title"] == CLASSES["mac-gpu"] for pn in panels) else ""))
            svgs.append((title, svg))
            if a.svg_dir:
                os.makedirs(a.svg_dir, exist_ok=True)
                with open(os.path.join(a.svg_dir, f"{m}-{p}.svg"), "w") as f:
                    f.write(svg)
                if a.md:
                    rel = os.path.relpath(os.path.join(a.svg_dir, f"{m}-{p}.svg"), os.path.dirname(os.path.abspath(a.md)))
                    md += [f"![{title}]({rel})", ""]
            md += ["<details><summary>" + html.escape(f"Numbers: {MODEL_TITLES[m]}, {PRECISION_TITLES[p]} (images/s, median / p90 "
                                                      "latency per batch)") + "</summary>", "", md_table(cells, m, p), "",
                   "</details>", ""]
    md += ["### Below 0.95x of the fastest engine", ""]
    if gaps:
        md += ["| Model | Precision | Device | Batch | Sharplight | Fastest | Ratio |", "|---|---|---|---:|---|---|---:|"]
        for g in gaps:
            sl = f"{g['sl']} {sr.fmt_full(g['sl_ips'])}" if g["sl_ips"] else g["sl"]
            md.append(f"| {MODEL_TITLES[g['model']]} | {g['precision']} | {CLASSES[g['class']].split(' (')[0]} | {g['batch']} | {sl} | {g['best']} "
                      f"{sr.fmt_full(g['best_ips'])} | {f'{g['ratio']:.2f}x' if g['sl_ips'] else 'failed gate'} |")
    else:
        md.append("None.")
    md += ["", "### Build and load times", "", "Engine build (TensorRT: ONNX parse + `build_serialized_network`; TensorRT EP: session "
           "creation + first run) against Sharplight's import + compile and ORT CUDA EP's session creation + first run, range over "
           "the batch sizes (one engine per batch size).", "", build_times(cells), ""]
    text = "\n".join(md)
    if a.md:
        old = open(a.md).read() if os.path.exists(a.md) else ""
        if "<!-- report -->" in old and "<!-- /report -->" in old:
            text = old[:old.index("<!-- report -->") + len("<!-- report -->")] + "\n\n" + text + "\n" + old[old.index("<!-- /report -->"):]
        with open(a.md, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    if a.html:
        parts = ["<!doctype html><html><head><meta charset=utf-8><title>#1491 vision transformer matrix</title><style>"
                 "body{font:15px system-ui,sans-serif;margin:2em auto;max-width:72em;padding:0 1em}svg{max-width:100%;height:auto}"
                 "</style></head><body><h1>Vision transformers: Sharplight vs ONNX Runtime vs TensorRT</h1>"]
        parts += [svg[svg.index("<svg"):] for _, svg in svgs]
        parts.append("</body></html>")
        with open(a.html, "w") as f:
            f.write("\n".join(parts))


if __name__ == "__main__":
    main()
