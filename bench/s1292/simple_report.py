#!/usr/bin/env python3
"""User-friendly benchmark report (#1388, charts #1392, bar charts #1444): tokens/sec of Sharplight, llama.cpp and vLLM on every
backend. usage:
  simple_report.py [results dir ...] [--model e4b,qwen27b] [--families q4,8bit,nvfp4] [--md out.md] [--svg-dir DIR]
                   [--svg-prefix NAME] [--html out.html] [--date TEXT] [--heading TEXT] [--intro TEXT ...]
Reads the #1292 matrix results (bench/s1292/run.sh, default bench/results/s1292) through table.py's loader.

One figure (a self-contained SVG, stdlib only) per model x bit width (4-bit / 8-bit / NVFP4) x phase:
- "Writing the answer": decode speed (tgN = 64 decode steps with N tokens already in the context).
- "Reading the prompt": prefill speed (ppN = a prompt of N tokens from an empty cache).
The figure holds one horizontal bar chart per context size (512 / 4K / 16K / 32K), all on one tokens/sec scale. Each chart has one
bar per engine x backend, grouped by backend (CUDA, Vulkan, Metal, each with its GPU), engines in a fixed order and colour
(Sharplight blue, llama.cpp orange, vLLM aqua), every bar labelled with its engine and value; the fastest bar of a backend has its
value in bold. File formats are not shown (#1444): an engine's bar is its fastest file of the bit width at that context size
(Sharplight runs both the GGUF and the safetensors file; llama.cpp only GGUF; vLLM safetensors, on Metal vllm-metal's MLX file).
Engines that cannot run (vLLM has no Vulkan backend) or a backend a model was not measured on (NOT_MEASURED) show a line of
text instead of a bar.
Each Sharplight bar keeps the commit it was measured at (the first "# <commit>" line of its result file); when a merged change
that targets the row (TARGETED_CHANGES) is not an ancestor of that commit, the report says the row predates it.
--md writes the Markdown with the SVGs (relative links) and a collapsed <details> table of the numbers under each figure; --html
is a stand-alone page with the same figures inline."""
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
# Fixed engine colours on every chart (validated categorical slots 1-3, adjacent pairs, light surface; the contrast warning of
# the lighter two is covered by the direct labels and the numbers table).
COLOURS = {"sharplight": "#257de0", "llama": "#f47230", "vllm": "#00b894"}
# Every engine's fixed colour across the reports (#1491 adds ONNX Runtime and TensorRT for the vision matrix: categorical slots 8 and 6,
# validated all-pairs with Sharplight's blue; COLOURS keeps the LLM reports' three).
ENGINE_COLOURS = dict(COLOURS, ort="#ec4647", tensorrt="#008a17")
# Line charts (svg_line_chart): marker per engine, dash per backend.
MARKERS = {"sharplight": "circle", "llama": "square", "vllm": "diamond", "ort": "square", "tensorrt": "diamond"}
DASHES = {"cuda": "", "vulkan": "7 4", "metal": "2 3", "cpu": "", "trt-ep": "2 3"}
HOST_HARDWARE = {
    "fedora-blackwell": "NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB)",
    "9031898e6dc8": "NVIDIA GeForce RTX 5090 (32 GB)",
    "fedora-ws": "NVIDIA GeForce RTX 4090 (24 GB)",
    "Mac-mini": "Apple M6 Mac mini (16 GB)",
}
SHORT_HARDWARE = {"fedora-blackwell": "RTX PRO 6000", "9031898e6dc8": "RTX 5090", "fedora-ws": "RTX 4090", "Mac-mini": "Apple M6"}
FAMILY_TITLES = {"q4": "4-bit", "8bit": "8-bit", "nvfp4": "NVFP4 (4-bit floating point)"}
PHASES = [("tg", "Writing the answer", "tokens/sec generated, with N tokens already in the context"),
          ("pp", "Reading the prompt", "tokens/sec of prompt processing for a prompt of N tokens")]
PANEL_TITLE = {"tg": "{} tokens of context", "pp": "prompt of {} tokens"}
# Backends a model was deliberately not measured on: one line in place of the backend's bars.
NOT_MEASURED = {("qwen27b", "metal"): "not measured: 27B doesn't fit a 16 GB Mac",
                ("qwen4", "metal"): "not measured: 35B-A3B doesn't fit a 16 GB Mac"}
# Merged changes that target specific Sharplight rows (model None = any; rows None = any; phases = the metric it changes).
# A row whose commit does not contain the change is marked as predating it (not re-measured).
TARGETED_CHANGES = [
    {"issue": 1340, "commit": "9dc9eb21b", "model": "qwen27b", "engine": "sharplight-cuda", "rows": ("nvfp4", "nvfp4-gguf"),
     "phases": ("pp",), "what": "CUDA FP4 prompt GEMM (producer warpgroup, 256 x 128 tiles)"},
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




def bar_of(data, status, manifest, names, eng, host, phase, model, commits, is_ancestor):
    """One engine x backend bar set: the fastest of the engine's files of the family at every context size.
    {engine, eng, values {ctx: tok/s}, files {ctx: name}, reason, partial, commits, predates}, or None when it never appears."""
    runs = []
    for name in names:
        vals = {int(m[2:]): v[0] for m, v in data.get((name, eng, host), {}).items() if m.startswith(phase)}
        st = status.get((name, eng, host))
        if vals or st:
            runs.append((name, vals, st))
    if not runs:
        return None
    values, files = {}, {}
    for name, vals, _ in runs:
        for c, v in vals.items():
            if c not in values or v > values[c]:
                values[c], files[c] = v, name
    notes = [short_reason(st[2]) for _, vals, st in runs if st and st[0] != "ok" and (vals or not values)]
    used = sorted(set(files.values()))
    commit_of = {n: commits.get((n, eng, host), "") for n in used}
    stale = []
    for n in used:
        for c in predates(model, eng, manifest[n]["row"], phase, commit_of[n], is_ancestor):
            if c not in stale:
                stale.append(c)
    return {"engine": table.split_engine(eng)[0], "eng": eng, "values": values, "files": files,
            "reason": "" if values else (notes[0] if notes else "no result"),
            "partial": notes[0] if values and notes else "",
            "commits": list(dict.fromkeys(commit_of[n] for n in used if commit_of[n])), "predates": stale}


def collect(data, status, manifest, model, family, phase, commits=None, is_ancestor=git_is_ancestor):
    """The bars of one figure: groups [{backend, host, note, bars [...]}] (one group per backend and host, bars in ENGINES
    order) and the context sizes. Each bar is its engine's fastest file of the family, whatever the file format."""
    commits = commits or {}
    names = [n for n, info in manifest.items() if info["model"] == model and info["family"] == family]
    keys = [k for k in list(data) + list(status) if k[0] in names]
    ctxs = sorted({int(m[2:]) for k in keys for m in data.get(k, {}) if m.startswith(phase)})
    groups = []
    for backend, _ in BACKENDS:
        hosts = sorted({k[2] for k in keys if table.split_engine(k[1])[1] == backend})
        if not hosts and (model, backend) in NOT_MEASURED:
            groups.append({"backend": backend, "host": "", "bars": [], "note": NOT_MEASURED[(model, backend)]})
            continue
        for host in hosts:
            bars = []
            for engine in ENGINES:
                b = bar_of(data, status, manifest, names, engine_id(engine, backend), host, phase, model, commits,
                           is_ancestor)
                if b:
                    bars.append(b)
            if bars:
                groups.append({"backend": backend, "host": host, "bars": bars, "note": ""})
    return groups, ctxs


def group_title(g):
    hw = SHORT_HARDWARE.get(g["host"], g["host"])
    return dict(BACKENDS)[g["backend"]], hw


def bar_path(x, y, w, h, r=4):
    """A horizontal bar anchored at x with a rounded data end (right side)."""
    r = min(r, w / 2, h / 2)
    if w <= 0:
        return ""
    return (f'<path d="M{x:.1f} {y:.1f}H{x + w - r:.1f}Q{x + w:.1f} {y:.1f} {x + w:.1f} {y + r:.1f}V{y + h - r:.1f}'
            f'Q{x + w:.1f} {y + h:.1f} {x + w - r:.1f} {y + h:.1f}H{x:.1f}Z"')


def svg_chart(title, subtitle, groups, ctxs, phase="tg", unit="tokens/sec"):
    """One self-contained SVG: a horizontal bar chart per context size (2 per row), one bar per engine x backend, grouped by
    backend; one x scale over every chart of the figure."""
    e = html.escape
    pw, cols = 470, 2
    label_w, value_w = 92, 52
    bw = pw - label_w - value_w  # bar area
    row_h, bar_h, head_h, gap = 20, 14, 22, 8
    body = sum(head_h + row_h * max(len(g["bars"]), 1) + gap for g in groups)
    ph = 30 + body + 30  # panel title + groups + axis
    head = 92
    width = 16 + cols * pw + (cols - 1) * 24 + 16
    nrows = (len(ctxs) + cols - 1) // cols
    height = head + nrows * (ph + 18) + 4
    xmax = max([v for g in groups for b in g["bars"] for v in b["values"].values()] or [1.0])
    step = nice_step(xmax)
    xmax = 4 * step
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="12">',
           f'<title>{e(title)}</title>',
           f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#d8d8d8"/>',
           f'<text x="16" y="24" font-size="15" font-weight="700" fill="#191919">{e(title)}</text>',
           f'<text x="16" y="43" fill="#666666">{e(subtitle)}</text>']
    lx = 16
    for eng in ENGINES:
        out.append(f'<rect x="{lx}" y="58" width="14" height="10" rx="2" fill="{COLOURS[eng]}"/>'
                   f'<text x="{lx + 20}" y="67" fill="#191919">{ENGINES[eng]}</text>')
        lx += 20 + 8 * len(ENGINES[eng]) + 18
    out.append(f'<text x="{lx + 8}" y="67" font-size="11" fill="#666666">Longer bar = faster. Bold value = fastest on its '
               f'backend.</text>')
    for i, c in enumerate(ctxs):
        x0 = 16 + (i % cols) * (pw + 24)
        y0 = head + (i // cols) * (ph + 18)
        bx = x0 + label_w
        out.append(f'<text x="{x0}" y="{y0 + 14}" font-size="13" font-weight="700" fill="#191919">'
                   f'{e(PANEL_TITLE.get(phase, "{}").format(table.ctx_label(c)))}</text>')
        top, bottom = y0 + 26, y0 + ph - 30
        for t in range(5):
            x = bx + bw * t / 4
            out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" '
                       f'stroke="{"#bbbbbb" if t == 0 else "#ececec"}"/>'
                       f'<text x="{x:.1f}" y="{bottom + 14}" text-anchor="middle" font-size="10.5" fill="#666666">'
                       f'{tick(step * t)}</text>')
        out.append(f'<text x="{bx + bw / 2:.1f}" y="{bottom + 27}" text-anchor="middle" font-size="10" fill="#666666">'
                   f'{e(unit)}</text>')
        y = top + 4
        for g in groups:
            bl, hw = group_title(g)
            out.append(f'<text x="{x0}" y="{y + 14}" font-size="12" font-weight="700" fill="#333333" stroke="#ffffff" stroke-width="4" paint-order="stroke">{e(bl)}'
                       + (f'<tspan font-weight="400" fill="#666666"> · {e(hw)}</tspan>' if hw else "") + '</text>')
            y += head_h
            if not g["bars"]:
                out.append(f'<text x="{bx + 4}" y="{y + 14}" font-style="italic" fill="#666666">{e(g["note"])}</text>')
                y += row_h + gap
                continue
            best = max((b["values"][c] for b in g["bars"] if c in b["values"]), default=None)
            for b in g["bars"]:
                name = ENGINES[b["engine"]]
                out.append(f'<text x="{bx - 8}" y="{y + 14}" text-anchor="end" fill="#191919">{e(name)}</text>')
                if c in b["values"]:
                    v = b["values"][c]
                    w = max(bw * v / xmax, 2)
                    out.append(f'<g>{bar_path(bx, y + 3, w, bar_h)} fill="{COLOURS[b["engine"]]}"/>'
                               f'<title>{e(name)}, {e(bl)}{" (" + e(hw) + ")" if hw else ""}, {table.ctx_label(c)}: '
                               f'{fmt_full(v)} tok/s</title></g>')
                    weight = "700" if v == best and sum(c in q["values"] for q in g["bars"]) > 1 else "400"
                    out.append(f'<text x="{bx + w + 5:.1f}" y="{y + 14}" font-size="11" font-weight="{weight}" '
                               f'fill="#191919">{fmt(v)}</text>')
                else:
                    why = b["reason"] or b["partial"] or "no result"
                    out.append(f'<text x="{bx + 4}" y="{y + 14}" font-size="11" font-style="italic" fill="#666666">'
                               f'{e(why)}</text>')
                y += row_h
            y += gap
    out.append("</svg>")
    return "\n".join(out) + "\n"


def marker(kind, x, y, colour):
    """A data marker (>= 8 px) with a 2 px surface ring so crossing lines stay readable."""
    ring = 'stroke="#ffffff" stroke-width="2"'
    if kind == "square":
        return f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5" fill="{colour}" {ring}/>'
    if kind == "diamond":
        return (f'<path d="M{x:.1f} {y - 6:.1f}L{x + 6:.1f} {y:.1f}L{x:.1f} {y + 6:.1f}L{x - 6:.1f} {y:.1f}Z" fill="{colour}" '
                f'{ring}/>')
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}" {ring}/>'


def svg_line_chart(title, subtitle, panels, xs, x_label, unit, legend, note="", per_row=2):
    """One self-contained SVG of line panels side by side (#1491), `per_row` panels per row (#1493: a second host's panels go below),
    each with its own y scale from 0.
    panels: [{title, series: [{label, engine, dash, values {x: v}, failed {x: short note}, tip}]}]; xs: the categorical x values
    (equally spaced); legend: [(engine, label)] in display order (colour + marker), plus the dash styles the panels use (label per
    dash key from `legend_dashes`). Lines end in a direct label (de-collided); a failed point is an x on the baseline with its note;
    every point has a hover <title>."""
    e = html.escape
    pw, ph = 380, 250
    left, right, top_pad, bottom = 58, 150, 42, 46
    cw = left + pw + right
    head = 98 if note else 84
    rows = max(1, -(-len(panels) // per_row))
    rh = top_pad + ph + bottom
    width = max(16 + cw * min(len(panels), per_row), 16 + 2 * cw)  # one panel keeps the two-panel width, so the header lines fit
    height = head + rh * rows + 8
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="12">',
           f'<title>{e(title)}</title>',
           f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#d8d8d8"/>',
           f'<text x="16" y="24" font-size="15" font-weight="700" fill="#191919">{e(title)}</text>',
           f'<text x="16" y="43" fill="#666666">{e(subtitle)}</text>']
    lx = 16
    for eng, label in legend:
        col = ENGINE_COLOURS[eng]
        out.append(f'<line x1="{lx}" y1="64" x2="{lx + 26}" y2="64" stroke="{col}" stroke-width="2"/>'
                   + marker(MARKERS[eng], lx + 13, 64, col) + f'<text x="{lx + 32}" y="68" fill="#191919">{e(label)}</text>')
        lx += 44 + 7 * len(label)
    used = []
    for p in panels:
        for s_ in p["series"]:
            if s_["dash"] not in used:
                used.append(s_["dash"])
    for key, label in legend_dashes(used):
        dash = f' stroke-dasharray="{DASHES[key]}"' if DASHES[key] else ""
        out.append(f'<line x1="{lx}" y1="64" x2="{lx + 30}" y2="64" stroke="#555555" stroke-width="2"{dash}/>'
                   f'<text x="{lx + 36}" y="68" fill="#191919">{e(label)}</text>')
        lx += 48 + 7 * len(label)
    if note:
        out.append(f'<text x="16" y="86" font-size="11" fill="#666666">{e(note)}</text>')
    n = max(len(xs) - 1, 1)
    for pi, p in enumerate(panels):
        px, py = 16 + (pi % per_row) * cw + left, head + (pi // per_row) * rh + top_pad
        vals = [v for s_ in p["series"] for v in s_["values"].values()]
        ymax = 4 * nice_step(max(vals or [1.0]))

        def X(i, px=px):
            return px + 18 + (pw - 36) * i / n

        def Y(v, py=py, ymax=ymax):
            return py + ph - ph * v / ymax

        out.append(f'<text x="{px}" y="{py - 22}" font-size="13" font-weight="700" fill="#191919">{e(p["title"])}</text>')
        for t in range(5):
            v = ymax * t / 4
            out.append(f'<line x1="{px}" y1="{Y(v):.1f}" x2="{px + pw}" y2="{Y(v):.1f}" stroke="{"#c2c2c2" if t == 0 else "#e7e7e7"}"/>'
                       f'<text x="{px - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="10.5" fill="#666666">{tick(v)}</text>')
        out.append(f'<text x="{px - 6}" y="{py - 9}" text-anchor="end" font-size="10" fill="#666666">{e(unit)}</text>')
        for i, x in enumerate(xs):
            out.append(f'<text x="{X(i):.1f}" y="{py + ph + 16}" text-anchor="middle" font-size="10.5" fill="#666666">{x}</text>')
        out.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 32}" text-anchor="middle" font-size="10" fill="#666666">'
                   f'{e(x_label)}</text>')
        labels = []
        fails = []
        for s_ in reversed(p["series"]):  # Sharplight (first) drawn last, on top
            col = ENGINE_COLOURS[s_["engine"]]
            pts = [(X(i), Y(s_["values"][x]), x) for i, x in enumerate(xs) if x in s_["values"]]
            dash = f' stroke-dasharray="{DASHES[s_["dash"]]}"' if DASHES[s_["dash"]] else ""
            if len(pts) > 1:
                out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts)}" fill="none" stroke="{col}" '
                           f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"{dash}/>')
            for a, b, x in pts:
                out.append(f'<g>{marker(MARKERS[s_["engine"]], a, b, col)}<title>{e(s_["label"])}, {e(x_label)} {x}: '
                           f'{fmt_full(s_["values"][x])} {e(unit)}{e(s_.get("tip", {}).get(x, ""))}</title></g>')
            for i, x in enumerate(xs):
                if x in s_.get("failed", {}):
                    a, b = X(i), py + ph - 8
                    out.append(f'<g><path d="M{a - 4:.1f} {b - 4:.1f}L{a + 4:.1f} {b + 4:.1f}M{a + 4:.1f} {b - 4:.1f}L{a - 4:.1f} '
                               f'{b + 4:.1f}" stroke="{col}" stroke-width="2.5"/><title>{e(s_["label"])}, {e(x_label)} {x}: '
                               f'{e(s_["failed"][x])}</title></g>')
                    fails.append(f'x {s_["label"]} at {x}: {s_["failed"][x]}')
            if pts:
                last = pts[-1]
                labels.append([last[0] + 9, last[1] + 4, f'{s_["label"]} {fmt(s_["values"][last[2]])}'])
        labels.sort(key=lambda t: t[1])
        for i in range(1, len(labels)):
            if labels[i][1] - labels[i - 1][1] < 13:
                labels[i][1] = labels[i - 1][1] + 13
        for a, b, text in labels:
            out.append(f'<text x="{a:.1f}" y="{b:.1f}" font-size="11" fill="#191919">{e(text)}</text>')
        for i, text in enumerate(fails[:4]):
            out.append(f'<text x="{px + 6}" y="{py + 12 + 13 * i}" font-size="10" fill="#666666">{e(text)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def legend_dashes(keys):
    """Legend entries of the dash styles a line chart uses (only those that differ from a plain line, plus CUDA when they do)."""
    names = {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "Metal", "trt-ep": "TensorRT EP"}
    styled = [k for k in keys if DASHES.get(k)]
    if not styled:
        return []
    return [(k, names[k]) for k in ["cuda"] + styled if k in names]


def numbers_rows(groups, ctxs):
    """One row per bar for the tables under each figure: {backend, engine, cells (None = whole-row note), note, commits,
    before}."""
    rows = []
    for g in groups:
        bl, hw = group_title(g)
        label = f"{bl} ({hw})" if hw else bl
        if not g["bars"]:
            rows.append({"backend": label, "engine": "", "cells": None, "note": g["note"], "commits": "", "before": ""})
            continue
        for b in g["bars"]:
            cells = [fmt_full(b["values"][c]) if c in b["values"] else None for c in ctxs] if b["values"] else None
            before = ", ".join(f"#{c['issue']}" for c in b["predates"])
            rows.append({"backend": label, "engine": ENGINES[b["engine"]], "cells": cells,
                         "note": b["reason"] or b["partial"] or "no result", "commits": ", ".join(b["commits"]),
                         "before": f"before {before}" if before else ""})
    return rows


def md_numbers(groups, ctxs):
    """The numbers of a figure as a Markdown table (for the collapsed <details> block)."""
    out = ["| Backend | Engine | " + " | ".join(table.ctx_label(c) for c in ctxs) + " | Sharplight commit |",
           "|---|---|" + "---:|" * len(ctxs) + "---|"]
    for r in numbers_rows(groups, ctxs):
        if r["cells"] is None:
            cells = [f"*{r['note']}*"] + [""] * (len(ctxs) - 1)
        else:
            cells = [v if v is not None else f"*{r['note']}*" for v in r["cells"]]
        at = " ".join(x for x in (f"`{r['commits']}`" if r["commits"] else "", f"({r['before']})" if r["before"] else "") if x)
        out.append(f"| {r['backend']} | {r['engine']} | " + " | ".join(cells) + f" | {at} |")
    return "\n".join(out)


def html_numbers(groups, ctxs):
    e = html.escape
    out = ["<table><tr><th>Backend</th><th>Engine</th>" + "".join(f"<th>{table.ctx_label(c)}</th>" for c in ctxs)
           + "<th>Sharplight commit</th></tr>"]
    for r in numbers_rows(groups, ctxs):
        if r["cells"] is None:
            cells = f'<td colspan="{len(ctxs)}"><i>{e(r["note"])}</i></td>'
        else:
            cells = "".join(f"<td>{v}</td>" if v is not None else f"<td><i>{e(r['note'])}</i></td>" for v in r["cells"])
        at = r["commits"] + (f" ({r['before']})" if r["before"] else "")
        out.append(f"<tr><td>{e(r['backend'])}</td><td>{e(r['engine'])}</td>{cells}<td>{e(at)}</td></tr>")
    out.append("</table>")
    return "".join(out)


def tally(charts):
    """Sharplight faster / comparisons, per competitor: every backend x context x phase where both have a bar."""
    out = {}
    for _, _, _, _, groups, ctxs in charts:
        for g in groups:
            sl = next((b for b in g["bars"] if b["engine"] == "sharplight"), None)
            for b in g["bars"]:
                if b["engine"] == "sharplight" or not sl:
                    continue
                for c in ctxs:
                    if c in b["values"] and c in sl["values"]:
                        won, total = out.get(b["engine"], (0, 0))
                        out[b["engine"]] = (won + (sl["values"][c] > b["values"][c]), total + 1)
    return out


def tally_text(t):
    parts = [f"{t[k][0]} of {t[k][1]} against {ENGINES[k]}" for k in ("llama", "vllm") if k in t]
    return ("Sharplight is faster in " + ", ".join(parts) + " (bars of the same backend, context size and phase)."
            if parts else "")


ABOUT = ("Each bar is one engine on one backend, at its fastest file of the bit width. Backends ran on different hardware "
         "(named next to each backend).")


def inline_html(text):
    """Markdown links and code spans of an --intro paragraph as HTML (the rest escaped)."""
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', out)


def hardware_lines(hosts):
    return [f"{', '.join(dict(BACKENDS)[b] for b in bs)}: {HOST_HARDWARE.get(h, h)}" for h, bs in hosts.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--model", default="e4b", help="comma-separated models of bench/s1292/models.tsv (e4b, qwen27b, qwen4)")
    ap.add_argument("--families", default="q4,8bit,nvfp4")
    ap.add_argument("--html")
    ap.add_argument("--md")
    ap.add_argument("--svg-dir", help="write one SVG figure per model x family x phase here; --md links them relative to itself")
    ap.add_argument("--svg-prefix", default="", help="file name prefix of the SVGs")
    ap.add_argument("--date", default="", help="measurement date line for the report")
    ap.add_argument("--heading", help="first line of the Markdown (without '# '), e.g. the docs/benchmarks/<issue>.md title")
    ap.add_argument("--intro", action="append", default=[], help="a paragraph under the opening line (repeatable)")
    a = ap.parse_args()
    dirs = a.dirs or [os.path.join(HERE, "..", "results", "s1292")]
    data, status, _ = table.load(dirs)
    manifest = table.load_manifest()
    commits = sharplight_commits(dirs)
    models = a.model.split(",")
    charts = []  # (model, family, phase key, phase title, groups, ctxs)
    for model in models:
        for family in a.families.split(","):
            for key, title, _ in PHASES:
                groups, ctxs = collect(data, status, manifest, model, family, key, commits)
                if ctxs and any(g["bars"] for g in groups):
                    charts.append((model, family, key, title, groups, ctxs))
    if not charts:
        sys.exit(f"no results for {a.model} in {', '.join(dirs)}")
    phase_text = {k: t for k, _, t in PHASES}
    title_of = {m: table.MODEL_TITLES.get(m, m) for m in models}

    svgs = {}
    for model, family, key, title, groups, ctxs in charts:
        svg = svg_chart(f"{title_of[model]}, {FAMILY_TITLES.get(family, family)}: {title}",
                        phase_text[key][0].upper() + phase_text[key][1:] + ", one chart per context size N.", groups, ctxs,
                        key)
        svgs[(model, family, key)] = svg
        if a.svg_dir:
            os.makedirs(a.svg_dir, exist_ok=True)
            with open(os.path.join(a.svg_dir, f"{a.svg_prefix}{model}-{family}-{key}.svg"), "w") as f:
                f.write(svg)

    def stale_lines(model):
        seen = {}
        for m, family, key, title, groups, ctxs in charts:
            if m != model:
                continue
            for g in groups:
                for b in g["bars"]:
                    for c in b["predates"]:
                        seen.setdefault(c["issue"], (c, set()))[1].add(
                            f"{dict(BACKENDS)[g['backend']]} {FAMILY_TITLES.get(family, family)} "
                            f"(`{', '.join(b['commits'])}`)")
        return [f"Sharplight bars measured before #{c['issue']} ({c['what']}) was merged: " + ", ".join(sorted(rows))
                + f". Not re-measured here: the charts show the older numbers ([benchmarks #{c['issue']}]({c['issue']}.md) has "
                + "the change's own measurements)."
                for c, rows in seen.values()]

    date = f" Measured {a.date}." if a.date else ""
    opening = (f"Speed in **tokens per second** (longer bar = faster), one request at a time, one bar chart per context "
               f"size.{date} {ABOUT}")
    md = ([f"# {a.heading}", ""] if a.heading else []) + [opening, ""] + [p + "\n" for p in a.intro]
    for model in models:
        mc = [c for c in charts if c[0] == model]
        if not mc:
            continue
        hosts = {}
        for c in mc:
            for g in c[4]:
                if g["host"]:
                    hosts.setdefault(g["host"], [])
                    if g["backend"] not in hosts[g["host"]]:
                        hosts[g["host"]].append(g["backend"])
        md += [f"## {title_of[model]}", "", "Hardware: " + "; ".join(hardware_lines(hosts)) + ".", ""]
        t = tally_text(tally(mc))
        if t:
            md += [t, ""]
        for line in stale_lines(model):
            md += [f"> {line}", ""]
        current = None
        for _, family, key, title, groups, ctxs in mc:
            if family != current:
                md += [f"### {FAMILY_TITLES.get(family, family)}", ""]
                current = family
            if a.svg_dir and a.md:
                rel = os.path.relpath(os.path.join(a.svg_dir, f"{a.svg_prefix}{model}-{family}-{key}.svg"),
                                      os.path.dirname(os.path.abspath(a.md)))
                md += [f"![{title_of[model]} {FAMILY_TITLES.get(family, family)}: {title}]({rel})", ""]
            md += ["<details><summary>" + html.escape(f"Numbers: {title} ({phase_text[key]}; columns = N)")
                   + "</summary>", "", md_numbers(groups, ctxs), "", "</details>", ""]
    md += ["Same settings for every engine: all layers on the GPU, flash attention, one request at a time, no speculative "
           "decoding, no prompt cache. Writing = 64 generated tokens after N tokens of context; reading = a prompt of N "
           "tokens. vLLM has no Vulkan backend; on Metal it is the vllm-metal plugin. Per-file numbers, same-file ratios "
           "and protocol: bench/s1292/README.md.", ""]
    text = "\n".join(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)

    if a.html:
        heading = a.heading or " / ".join(title_of.values()) + ": Sharplight vs llama.cpp vs vLLM"
        parts = ["<!doctype html><html><head><meta charset=utf-8>", f"<title>{html.escape(heading)}</title><style>",
                 "body{font:15px system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:2em auto;max-width:66em;"
                 "color:#191919;background:#fff;padding:0 1em}table{border-collapse:collapse;margin:0.5em 0 1.5em}"
                 "th,td{border:1px solid #ccc;padding:4px 10px}td{text-align:right;font-variant-numeric:tabular-nums}"
                 "th{background:#f2f2f2}p.small{color:#555;font-size:13px}svg{max-width:100%;height:auto}</style></head><body>",
                 f"<h1>{html.escape(heading)}</h1><p>{html.escape(opening.replace('**', ''))}</p>"]
        parts += [f"<p>{inline_html(p)}</p>" for p in a.intro]
        current = None
        for model, family, key, title, groups, ctxs in charts:
            if model != current:
                parts.append(f"<h2>{html.escape(title_of[model])}</h2>")
                t = tally_text(tally([c for c in charts if c[0] == model]))
                if t:
                    parts.append(f"<p>{html.escape(t)}</p>")
                parts += [f"<p class=small>{html.escape(line)}</p>" for line in stale_lines(model)]
                current = model
            svg = svgs[(model, family, key)]
            parts.append(svg[svg.index("<svg"):])
            parts.append(f"<details><summary>Numbers</summary>{html_numbers(groups, ctxs)}</details>")
        parts.append("</body></html>")
        with open(a.html, "w") as f:
            f.write("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
