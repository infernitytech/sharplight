#!/usr/bin/env python3
"""User-friendly benchmark report (#1388, charts #1392): tokens/sec of Sharplight, llama.cpp and vLLM per backend, drawn as
line charts. usage:
  simple_report.py [results dir ...] [--model e4b,qwen27b] [--families q4,8bit,nvfp4] [--md out.md] [--svg-dir DIR]
                   [--svg-prefix NAME] [--html out.html] [--date TEXT] [--heading TEXT] [--intro TEXT ...]
Reads the #1292 matrix results (bench/s1292/run.sh, default bench/results/s1292) through table.py's loader.

One chart (a self-contained SVG, stdlib only) per model x quantization family x phase:
- "Writing the answer": decode speed (tgN = 64 decode steps with N tokens already in the context).
- "Reading the prompt": prefill speed (ppN = a prompt of N tokens from an empty cache).
x = context size (512 / 4K / 16K / 32K), y = tokens/sec. Every comparison is same-file: the chart is a grid of panels, one row
per file format (GGUF: Sharplight vs llama.cpp, which reads only GGUF; safetensors: Sharplight vs vLLM, which does not run
Q4_K_M / Q8_0 GGUFs as a first-class format) and one column per backend (CUDA solid lines, Vulkan dashed, Metal dotted). On
Metal vLLM is the vllm-metal plugin, which runs MLX files: that panel says so. Engine colours are fixed (Sharplight blue,
llama.cpp orange, vLLM aqua, each with its own marker shape). Both panels of a backend share their y scale; backends on different
hardware are not compared. Engines that cannot run (vLLM has no Vulkan backend) or a backend a model was not measured on
(NOT_MEASURED) show one line of text instead of a plot.
Each Sharplight series names the commit it was measured at (the first "# <commit>" line of its result file); when a merged change
that targets the row (TARGETED_CHANGES) is not an ancestor of that commit, the panel and the report say the row predates it.
--md writes the Markdown with the SVGs (relative links) and a collapsed <details> table of the numbers under each chart; --html
is a stand-alone page with the same charts inline."""
import argparse
import html
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402  (bench/s1292/table.py: load(), load_manifest(), host_dirs(), split_engine(), ctx_label())

BACKENDS = [("cuda", "CUDA"), ("vulkan", "Vulkan"), ("metal", "Metal")]
ENGINES = {"sharplight": "Sharplight", "llama": "llama.cpp", "vllm": "vLLM"}
# Fixed engine colours on every chart (validated categorical slots 1-3, all pairs, light surface) + a marker per engine.
COLOURS = {"sharplight": "#257de0", "llama": "#f47230", "vllm": "#00b894"}
MARKERS = {"sharplight": "circle", "llama": "square", "vllm": "diamond"}
DASH = {"cuda": "", "vulkan": "7 4", "metal": "0.1 5"}  # solid / dashed / dotted (round caps)
STYLE_NAME = {"cuda": "solid", "vulkan": "dashed", "metal": "dotted"}
# Rows of the chart grid: Sharplight's file of that format against the engine that reads the same file.
PAIRINGS = [("gguf", "GGUF", "llama"), ("hf", "safetensors", "vllm")]
HOST_HARDWARE = {
    "fedora-blackwell": "NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB)",
    "9031898e6dc8": "NVIDIA GeForce RTX 5090 (32 GB)",
    "fedora-ws": "NVIDIA GeForce RTX 4090 (24 GB)",
    "Mac-mini": "Apple M6 Mac mini (16 GB)",
}
SHORT_HARDWARE = {"fedora-blackwell": "RTX PRO 6000", "9031898e6dc8": "RTX 5090", "fedora-ws": "RTX 4090", "Mac-mini": "Apple M6"}
CHECKPOINT_LABEL = {"q4_k_m": "Q4_K_M", "w4a16": "W4A16", "mlx-4bit": "MLX 4-bit", "q8_0": "Q8_0", "fp8": "FP8",
                    "mlx-8bit": "MLX 8-bit", "nvfp4": "NVFP4", "nvfp4-gguf": "NVFP4", "mlx-nvfp4": "MLX NVFP4"}
FAMILY_TITLES = {"q4": "4-bit", "8bit": "8-bit", "nvfp4": "NVFP4 (4-bit floating point)"}
PHASES = [("tg", "Writing the answer", "tokens/sec generated, with N tokens already in the context"),
          ("pp", "Reading the prompt", "tokens/sec of prompt processing for a prompt of N tokens")]
# Backends a model was deliberately not measured on: one line in place of the panel column.
NOT_MEASURED = {("qwen27b", "metal"): "not measured: 27B doesn't fit a 16 GB Mac"}
# Merged changes that target specific Sharplight rows (model None = any; rows None = any; phases = the metric it changes).
# A row whose commit does not contain the change is marked as predating it (not re-measured).
TARGETED_CHANGES = [
    {"issue": 1332, "commit": "a958857fd", "model": "qwen27b", "engine": "sharplight-vulkan", "rows": None, "phases": ("pp",),
     "what": "Vulkan long-context prefill on Qwen3.8-27B"},
    {"issue": 1345, "commit": "45cfd44d2", "model": None, "engine": "sharplight-cuda", "rows": ("w4a16",), "phases": ("pp",),
     "what": "CUDA AWQ / GPTQ group-128 prompt GEMMs"},
    {"issue": 1325, "commit": "04ac255e4", "model": "e4b", "engine": "sharplight-vulkan", "rows": ("nvfp4",), "phases": ("pp",),
     "what": "Vulkan prefill with an FP8 KV cache"},
    {"issue": 1310, "commit": "5238687ea", "model": "e4b", "engine": "sharplight-metal", "rows": None, "phases": ("pp",),
     "what": "Metal prompt GEMMs on Gemma 4 E4B"},
]
COMMIT = re.compile(r"^# ([0-9a-f]{7,40})\b")


def engine_id(engine, backend):
    """The matrix's engine id: vLLM on CUDA is plain `vllm`."""
    return "vllm" if (engine, backend) == ("vllm", "cuda") else f"{engine}-{backend}"


def short_reason(note):
    note = note or ""
    if "no Vulkan backend" in note:
        return "not available (no Vulkan backend)"
    if "does not fit" in note:
        return "out of memory"
    return note.split(":", 1)[0] or "no result"


def fmt(v):
    """Readable tokens/sec: 29.5K, 285, 44.2."""
    if v >= 10000:
        return f"{v / 1000:.1f}K"
    if v >= 1000:
        return f"{v / 1000:.2f}K"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def fmt_full(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:,.1f}"


def sharplight_commits(dirs):
    """(name, engine, host) -> the commit its Sharplight result file was measured at."""
    out = {}
    for d in table.host_dirs(dirs):
        host = os.path.basename(os.path.normpath(d))
        for f in sorted(os.listdir(d)):
            if f.startswith("sharplight-") and f.endswith(".txt") and "_" in f:
                eng, name = f[:-4].split("_", 1)
                with open(os.path.join(d, f)) as fh:
                    for line in fh:
                        m = COMMIT.match(line)
                        if m:
                            out[(name, eng, host)] = m.group(1)
                            break
    return out


def git_is_ancestor(change, commit):
    """True / False when git knows both commits, None otherwise."""
    try:
        r = subprocess.run(["git", "-C", HERE, "merge-base", "--is-ancestor", change, commit], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return {0: True, 1: False}.get(r.returncode)


def predates(model, eng, row, phase, commit, is_ancestor=git_is_ancestor):
    """The targeted changes a Sharplight row measured at `commit` does not contain."""
    out = []
    if not commit:
        return out
    for c in TARGETED_CHANGES:
        if c["engine"] != eng or (c["model"] and c["model"] != model) or (c["rows"] and row not in c["rows"]) \
                or phase not in c["phases"]:
            continue
        if is_ancestor(c["commit"], commit) is False:
            out.append(c)
    return out


def series_of(data, status, manifest, name, eng, host, phase):
    """{engine, values {ctx: tok/s}, reason, checkpoint, format, row} of one engine x file, or None when it never appears."""
    vals = {int(m[2:]): v[0] for m, v in data.get((name, eng, host), {}).items() if m.startswith(phase)}
    st = status.get((name, eng, host))
    if not vals and not st:
        return None
    info = manifest[name]
    return {"engine": table.split_engine(eng)[0], "eng": eng, "name": name, "row": info["row"], "format": info["format"],
            "checkpoint": CHECKPOINT_LABEL.get(info["row"], info["row"]), "values": vals,
            "reason": "" if vals else short_reason(st[2] if st else ""),
            "partial": short_reason(st[2]) if vals and st and st[0] != "ok" else ""}


def collect(data, status, manifest, model, family, phase, commits=None, is_ancestor=git_is_ancestor):
    """The panels of one chart: [{backend, host, pairing, label, series [...], note}] and the contexts.
    A panel holds Sharplight's file of the pairing's format and the competitor on the same file (on Metal vLLM's MLX file)."""
    commits = commits or {}
    names = [n for n, info in manifest.items() if info["model"] == model and info["family"] == family]
    by_format = {info["format"]: n for n, info in ((n, manifest[n]) for n in names)}
    keys = [k for k in list(data) + list(status) if k[0] in names]
    ctxs = sorted({int(m[2:]) for k in keys for m in data.get(k, {}) if m.startswith(phase)})
    panels = []
    for backend, _ in BACKENDS:
        hosts = sorted({k[2] for k in keys if table.split_engine(k[1])[1] == backend})
        if not hosts and (model, backend) in NOT_MEASURED:
            panels.append({"backend": backend, "host": "", "pairing": None, "series": [],
                           "note": NOT_MEASURED[(model, backend)]})
            continue
        for host in hosts:
            for fmt_key, fmt_label, rival in PAIRINGS:
                series = []
                name = by_format.get(fmt_key)
                if name:
                    s = series_of(data, status, manifest, name, f"sharplight-{backend}", host, phase)
                    if s:
                        s["commit"] = commits.get((name, f"sharplight-{backend}", host), "")
                        s["predates"] = predates(model, s["eng"], s["row"], phase, s["commit"], is_ancestor)
                        series.append(s)
                rival_name = name
                if rival == "vllm" and backend == "metal":
                    rival_name = by_format.get("mlx")
                if rival_name:
                    s = series_of(data, status, manifest, rival_name, engine_id(rival, backend), host, phase)
                    if s:
                        series.append(s)
                if not series:
                    continue
                label = f"{fmt_label}: Sharplight vs {ENGINES[rival]}"
                if rival == "vllm" and backend == "metal":
                    label = f"{fmt_label} vs MLX: Sharplight vs vLLM"
                panels.append({"backend": backend, "host": host, "pairing": fmt_key, "label": label, "series": series,
                               "note": ""})
    return panels, ctxs


def nice_step(v):
    """The tick step of an axis with 4 steps reaching at least v: 1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 x 10^k."""
    if v <= 0:
        return 0.25
    raw = v / 4
    k = 10 ** (len(str(int(raw))) - 1) if raw >= 1 else 0.1
    while k * 10 < raw:
        k *= 10
    while k > raw:
        k /= 10
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * k >= raw:
            return m * k
    return 10 * k


def tick(v):
    """Axis tick text: 0, 10, 2.5K, 40K."""
    if v >= 1000:
        t = f"{v / 1000:.2f}".rstrip("0").rstrip(".")
        return f"{t}K"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def marker(kind, x, y, colour):
    if kind == "square":
        return f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{colour}" stroke="#ffffff" stroke-width="1.5"/>'
    if kind == "diamond":
        return (f'<path d="M{x:.1f} {y - 5.5:.1f}L{x + 5.5:.1f} {y:.1f}L{x:.1f} {y + 5.5:.1f}L{x - 5.5:.1f} {y:.1f}Z" '
                f'fill="{colour}" stroke="#ffffff" stroke-width="1.5"/>')
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}" stroke="#ffffff" stroke-width="1.5"/>'


def series_name(s, backend):
    fmtname = {"gguf": "GGUF", "hf": "safetensors", "mlx": "MLX"}.get(s["format"], s["format"])
    ck = s["checkpoint"] if s["checkpoint"].startswith(fmtname) else f"{fmtname} {s['checkpoint']}"
    return f"{ENGINES[s['engine']]} ({ck})"


def svg_chart(title, subtitle, panels, ctxs, unit="tok/s"):
    """One self-contained SVG: a grid of panels, columns = backend (+ host), rows = file pairing."""
    e = html.escape
    cols = []
    for p in panels:
        key = (p["backend"], p["host"])
        if key not in cols:
            cols.append(key)
    rows = [k for k, _, _ in PAIRINGS if any(p["pairing"] == k for p in panels)] or [None]
    pw, ph = 230, 170  # plot area of a panel
    left, right, top_pad, bottom = 52, 58, 40, 34
    cw, rh = left + pw + right, top_pad + ph + bottom
    head = 112
    width = max(cw * len(cols) + 16, 640)
    height = head + rh * len(rows) + 12
    # y scale per backend column (both file rows share it), over every series of the column.
    top = {}
    for p in panels:
        for s in p["series"]:
            for v in s["values"].values():
                top[(p["backend"], p["host"])] = max(top.get((p["backend"], p["host"]), 0), v)
    top = {h: 4 * nice_step(v * 1.2) for h, v in top.items()}  # headroom for the panel notes
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="12">',
           f'<title>{e(title)}</title>',
           f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#d8d8d8"/>',
           f'<text x="16" y="24" font-size="15" font-weight="700" fill="#191919">{e(title)}</text>',
           f'<text x="16" y="43" fill="#666666">{e(subtitle)}</text>']
    # Legend: engine colours + markers, backend line styles.
    lx = 16
    for eng in ("sharplight", "llama", "vllm"):
        out.append(f'<line x1="{lx}" y1="64" x2="{lx + 26}" y2="64" stroke="{COLOURS[eng]}" stroke-width="2.5"/>'
                   + marker(MARKERS[eng], lx + 13, 64, COLOURS[eng])
                   + f'<text x="{lx + 32}" y="68" fill="#191919">{ENGINES[eng]}</text>')
        lx += 40 + 8 * len(ENGINES[eng]) + 14
    lx += 10
    for b, label in BACKENDS:
        if not any(p["backend"] == b for p in panels):
            continue
        dash = f' stroke-dasharray="{DASH[b]}"' if DASH[b] else ""
        out.append(f'<line x1="{lx}" y1="64" x2="{lx + 30}" y2="64" stroke="#555555" stroke-width="2.5" '
                   f'stroke-linecap="round"{dash}/><text x="{lx + 36}" y="68" fill="#191919">{label}</text>')
        lx += 44 + 8 * len(label) + 10
    out.append(f'<text x="16" y="88" font-size="11" fill="#666666">Higher is better. Each panel compares engines on the same '
               f'file and the same GPU; both panels of a backend share their scale.</text>')
    for ci, (backend, host) in enumerate(cols):
        x0 = 8 + ci * cw
        bl = dict(BACKENDS)[backend]
        hw = SHORT_HARDWARE.get(host, host)
        out.append(f'<text x="{x0 + left + pw / 2}" y="{head + 2}" text-anchor="middle" font-size="13" font-weight="700" '
                   f'fill="#191919">{e(bl + (" · " + hw if hw else ""))}</text>')
        for ri, rk in enumerate(rows):
            y0 = head + ri * rh
            p = next((q for q in panels if (q["backend"], q["host"]) == (backend, host) and q["pairing"] == rk), None)
            if p is None and rows != [None]:
                p = next((q for q in panels if (q["backend"], q["host"]) == (backend, host) and q["pairing"] is None), None)
                if p is not None and ri > 0:
                    continue  # a not-measured column spans every row
            px, py = x0 + left, y0 + top_pad
            if p is None or p["pairing"] is None:
                text = p["note"] if p else "no result"
                span = rh * len(rows) - top_pad - bottom if p else ph
                out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{span}" rx="6" fill="#f4f4f4"/>'
                           f'<text x="{px + pw / 2}" y="{py + span / 2 + 4}" text-anchor="middle" fill="#666666" '
                           f'font-style="italic">{e(text)}</text>')
                continue
            out.append(f'<text x="{px}" y="{py - 10}" font-size="12" font-weight="600" fill="#333333">{e(p["label"])}</text>')
            ymax = top.get((backend, host), 1.0)
            n = max(len(ctxs) - 1, 1)

            def X(i):
                return px + 14 + (pw - 28) * i / n

            def Y(v):
                return py + ph - ph * v / ymax

            for t in range(5):
                v = ymax * t / 4
                y = Y(v)
                out.append(f'<line x1="{px}" y1="{y:.1f}" x2="{px + pw}" y2="{y:.1f}" stroke="{"#bbbbbb" if t == 0 else "#ececec"}"/>'
                           f'<text x="{px - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" fill="#666666">'
                           f'{tick(v)}</text>')
            out.append(f'<text x="{px - 6}" y="{py - 10}" text-anchor="end" font-size="10" fill="#666666">{e(unit)}</text>')
            for i, c in enumerate(ctxs):
                out.append(f'<text x="{X(i):.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10.5" fill="#666666">'
                           f'{table.ctx_label(c)}</text>')
            out.append(f'<text x="{px + pw / 2}" y="{py + ph + 29}" text-anchor="middle" font-size="10" fill="#666666">'
                       f'context (tokens)</text>')
            labels = []  # end labels (x, y, text) to de-collide
            notes = []
            for s in reversed(p["series"]):  # the competitor first, Sharplight on top
                col = COLOURS[s["engine"]]
                if not s["values"]:
                    notes.append(f"{ENGINES[s['engine']]}: {s['reason']}")
                    continue
                pts = [(X(i), Y(s["values"][c]), c) for i, c in enumerate(ctxs) if c in s["values"]]
                dash = f' stroke-dasharray="{DASH[backend]}"' if DASH[backend] else ""
                width_ = 2.5 if backend == "metal" else 2
                out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)}" fill="none" stroke="{col}" '
                           f'stroke-width="{width_}" stroke-linecap="round" stroke-linejoin="round"{dash}/>')
                for x, y, c in pts:
                    out.append(f'<g>{marker(MARKERS[s["engine"]], x, y, col)}<title>{e(series_name(s, backend))}, '
                               f'{table.ctx_label(c)}: {fmt_full(s["values"][c])} tok/s</title></g>')
                last = pts[-1]
                labels.append([last[0] + 8, last[1] + 4, fmt(s["values"][last[2]])])
                missing = [c for c in ctxs if c not in s["values"]]
                if missing:
                    notes.append(f"{ENGINES[s['engine']]} {', '.join(table.ctx_label(c) for c in missing)}: "
                                 f"{s['partial'] or 'no result'}")
            labels.sort(key=lambda t: t[1])
            for i in range(1, len(labels)):
                if labels[i][1] - labels[i - 1][1] < 13:
                    labels[i][1] = labels[i - 1][1] + 13
            for x, y, text in labels:
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="11" font-weight="600" fill="#191919">{e(text)}</text>')
            sl = next((s for s in p["series"] if s["engine"] == "sharplight"), None)
            if sl and sl.get("commit"):
                stale = "".join(f", predates #{c['issue']}" for c in sl["predates"])
                notes.append(f"Sharplight at {sl['commit']}{stale}")
            for i, text in enumerate(notes):
                out.append(f'<text x="{px + 6}" y="{py + 13 + 13 * i}" font-size="10" fill="#666666">{e(text)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def md_numbers(panels, ctxs):
    """The numbers of a chart as a Markdown table (for the collapsed <details> block)."""
    out = ["| Backend | Files | Engine | " + " | ".join(table.ctx_label(c) for c in ctxs) + " | Measured at |",
           "|---|---|---|" + "---:|" * len(ctxs) + "---|"]
    for p in panels:
        bl = dict(BACKENDS)[p["backend"]]
        if p["pairing"] is None:
            out.append(f"| {bl} | | | *{p['note']}* |" + " |" * len(ctxs))
            continue
        for s in p["series"]:
            if s["values"]:
                cells = [fmt_full(s["values"][c]) if c in s["values"] else f"*{s['partial'] or 'no result'}*" for c in ctxs]
            else:
                cells = [f"*{s['reason']}*"] + [""] * (len(ctxs) - 1)
            at = f"`{s['commit']}`" if s.get("commit") else ""
            if s.get("predates"):
                at += " (before " + ", ".join(f"#{c['issue']}" for c in s["predates"]) + ")"
            out.append(f"| {bl} | {p['label'].split(':')[0]} | {series_name(s, p['backend'])} | " + " | ".join(cells)
                       + f" | {at} |")
    return "\n".join(out)


def html_numbers(panels, ctxs):
    out = ["<table><tr><th>Backend</th><th>Files</th><th>Engine</th>" + "".join(f"<th>{table.ctx_label(c)}</th>" for c in ctxs)
           + "<th>Measured at</th></tr>"]
    for p in panels:
        bl = dict(BACKENDS)[p["backend"]]
        if p["pairing"] is None:
            out.append(f'<tr><td>{bl}</td><td colspan="{len(ctxs) + 3}"><i>{html.escape(p["note"])}</i></td></tr>')
            continue
        for s in p["series"]:
            cells = "".join(f"<td>{fmt_full(s['values'][c])}</td>" if c in s["values"]
                            else f"<td><i>{html.escape(s['reason'] or s['partial'] or 'no result')}</i></td>" for c in ctxs)
            at = s.get("commit", "") + "".join(f" (before #{c['issue']})" for c in s.get("predates", []))
            out.append(f"<tr><td>{bl}</td><td>{html.escape(p['label'].split(':')[0])}</td>"
                       f"<td>{html.escape(series_name(s, p['backend']))}</td>{cells}<td>{html.escape(at)}</td></tr>")
    out.append("</table>")
    return "".join(out)


def same_file_tally(charts):
    """Sharplight faster / points, per competitor: ('llama', ...) GGUF vs GGUF, ('vllm', ...) same safetensors on CUDA,
    ('vllm-mlx', ...) Metal against vllm-metal's MLX file (different format)."""
    tally = {}
    for _, _, _, _, panels, ctxs in charts:
        for p in panels:
            sl = next((s for s in p["series"] if s["engine"] == "sharplight"), None)
            for s in p["series"]:
                if s["engine"] == "sharplight" or not sl:
                    continue
                key = "vllm-mlx" if s["format"] == "mlx" else s["engine"]
                for c in ctxs:
                    if c in s["values"] and c in sl["values"]:
                        won, total = tally.get(key, (0, 0))
                        tally[key] = (won + (sl["values"][c] > s["values"][c]), total + 1)
    return tally


def tally_text(tally):
    parts = []
    for key, text in (("llama", "against llama.cpp (same GGUF)"), ("vllm", "against vLLM (same safetensors)"),
                      ("vllm-mlx", "against vllm-metal (its MLX file of the same bit width)")):
        if key in tally:
            parts.append(f"{tally[key][0]} of {tally[key][1]} {text}")
    return "Points where Sharplight is faster (backend x context x phase): " + ", ".join(parts) + "." if parts else ""


FAIRNESS = ("Every line pair runs the same file: llama.cpp reads only GGUF and vLLM does not run Q4_K_M / Q8_0 GGUFs as a "
            "first-class format, so each competitor runs its native file of the same bit width and Sharplight runs both, "
            "Sharplight (GGUF) against llama.cpp and Sharplight (safetensors) against vLLM.")


def hardware_lines(hosts):
    return [f"{', '.join(dict(BACKENDS)[b] for b in bs)}: {HOST_HARDWARE.get(h, h)}" for h, bs in hosts.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--model", default="e4b", help="comma-separated models of bench/s1292/models.tsv (e4b, qwen27b)")
    ap.add_argument("--families", default="q4,8bit,nvfp4")
    ap.add_argument("--html")
    ap.add_argument("--md")
    ap.add_argument("--svg-dir", help="write one SVG chart per model x family x phase here; --md links them relative to itself")
    ap.add_argument("--svg-prefix", default="", help="file name prefix of the SVGs")
    ap.add_argument("--date", default="", help="measurement date line for the report")
    ap.add_argument("--heading", help="first line of the Markdown (without '# '), e.g. the docs/benchmarks/<issue>.md title")
    ap.add_argument("--intro", action="append", default=[], help="a paragraph under the fairness line (repeatable)")
    a = ap.parse_args()
    dirs = a.dirs or [os.path.join(HERE, "..", "results", "s1292")]
    data, status, _ = table.load(dirs)
    manifest = table.load_manifest()
    commits = sharplight_commits(dirs)
    models = a.model.split(",")
    charts = []  # (model, family, phase key, phase title, panels, ctxs)
    for model in models:
        for family in a.families.split(","):
            for key, title, _ in PHASES:
                panels, ctxs = collect(data, status, manifest, model, family, key, commits)
                if ctxs and any(p["series"] for p in panels):
                    charts.append((model, family, key, title, panels, ctxs))
    if not charts:
        sys.exit(f"no results for {a.model} in {', '.join(dirs)}")
    phase_text = {k: t for k, _, t in PHASES}
    title_of = {m: table.MODEL_TITLES.get(m, m) for m in models}

    svgs = {}
    for model, family, key, title, panels, ctxs in charts:
        svg = svg_chart(f"{title_of[model]}, {FAMILY_TITLES.get(family, family)}: {title}",
                        phase_text[key].replace("N tokens", "N (x axis) tokens") + ".", panels, ctxs)
        svgs[(model, family, key)] = svg
        if a.svg_dir:
            os.makedirs(a.svg_dir, exist_ok=True)
            with open(os.path.join(a.svg_dir, f"{a.svg_prefix}{model}-{family}-{key}.svg"), "w") as f:
                f.write(svg)

    def stale_lines(model):
        seen = {}
        for m, family, key, title, panels, ctxs in charts:
            if m != model:
                continue
            for p in panels:
                for s in p["series"]:
                    for c in s.get("predates", []):
                        seen.setdefault(c["issue"], (c, set()))[1].add(
                            f"{dict(BACKENDS)[p['backend']]} {series_name(s, p['backend']).split('(', 1)[1][:-1]} "
                            f"(`{s['commit']}`)")
        return [f"Sharplight rows measured before #{c['issue']} ({c['what']}) was merged: " + ", ".join(sorted(rows))
                + f". Not re-measured here: the charts show the older numbers ([benchmarks #{c['issue']}]({c['issue']}.md) has "
                + "the change's own measurements)."
                for c, rows in seen.values()]

    date = f" Measured {a.date}." if a.date else ""
    md = ([f"# {a.heading}", ""] if a.heading else []) + [FAIRNESS, ""] + [p + "\n" for p in a.intro]
    md += [f"Speed in **tokens per second** (higher is better) at different context sizes, one request at a time.{date} "
           "Backends ran on different hardware, so compare engines within a panel, not backends with each other.", ""]
    for model in models:
        mc = [c for c in charts if c[0] == model]
        if not mc:
            continue
        hosts = {}
        for c in mc:
            for p in c[4]:
                if p["host"]:
                    hosts.setdefault(p["host"], [])
                    if p["backend"] not in hosts[p["host"]]:
                        hosts[p["host"]].append(p["backend"])
        md += [f"## {title_of[model]}", "", "Hardware: " + "; ".join(hardware_lines(hosts)) + ".", ""]
        notes = [p["note"] for c in mc for p in c[4] if p["pairing"] is None]
        if notes:
            md += [f"Metal: {sorted(set(notes))[0]}. vLLM Vulkan: not available (vLLM has no Vulkan backend).", ""]
        tally = tally_text(same_file_tally(mc))
        if tally:
            md += [tally, ""]
        for line in stale_lines(model):
            md += [f"> {line}", ""]
        current = None
        for _, family, key, title, panels, ctxs in mc:
            if family != current:
                md += [f"### {FAMILY_TITLES.get(family, family)}", ""]
                current = family
            if a.svg_dir and a.md:
                rel = os.path.relpath(os.path.join(a.svg_dir, f"{a.svg_prefix}{model}-{family}-{key}.svg"),
                                      os.path.dirname(os.path.abspath(a.md)))
                md += [f"![{title_of[model]} {FAMILY_TITLES.get(family, family)}: {title}]({rel})", ""]
            md += ["<details><summary>" + html.escape(f"Numbers: {title} ({phase_text[key]}; columns = N)")
                   + "</summary>", "", md_numbers(panels, ctxs), "", "</details>", ""]
    md += ["Same settings for every engine: all layers on the GPU, flash attention, one request at a time, no speculative "
           "decoding, no prompt cache. Writing = 64 generated tokens after N tokens of context; reading = a prompt of N "
           "tokens. Full numbers, same-file ratios and protocol: bench/s1292/README.md.", ""]
    text = "\n".join(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)

    if a.html:
        heading = a.heading or " / ".join(title_of.values()) + ": Sharplight vs llama.cpp vs vLLM"
        parts = ["<!doctype html><html><head><meta charset=utf-8>", f"<title>{html.escape(heading)}</title><style>",
                 "body{font:15px system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:2em auto;max-width:62em;"
                 "color:#191919;background:#fff;padding:0 1em}table{border-collapse:collapse;margin:0.5em 0 1.5em}"
                 "th,td{border:1px solid #ccc;padding:4px 10px}td{text-align:right;font-variant-numeric:tabular-nums}"
                 "th{background:#f2f2f2}p.small{color:#555;font-size:13px}svg{max-width:100%;height:auto}</style></head><body>",
                 f"<h1>{html.escape(heading)}</h1><p>{html.escape(FAIRNESS)}</p>"]
        parts += [f"<p>{html.escape(p)}</p>" for p in a.intro]
        current = None
        for model, family, key, title, panels, ctxs in charts:
            if model != current:
                parts.append(f"<h2>{html.escape(title_of[model])}</h2>")
                parts += [f"<p class=small>{html.escape(line)}</p>" for line in stale_lines(model)]
                current = model
            svg = svgs[(model, family, key)]
            parts.append(svg[svg.index("<svg"):])
            parts.append(f"<details><summary>Numbers</summary>{html_numbers(panels, ctxs)}</details>")
        parts.append("</body></html>")
        with open(a.html, "w") as f:
            f.write("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
