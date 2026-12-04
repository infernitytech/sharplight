#!/usr/bin/env python3
"""User-friendly benchmark report (#1388): Gemma 4 E4B tokens/sec on Sharplight, llama.cpp and vLLM per backend. usage:
  simple_report.py [results dir ...] [--model e4b] [--families q4,8bit,nvfp4] [--html out.html] [--md out.md]
                   [--svg-dir DIR] [--svg-prefix NAME] [--date TEXT]
                   [--heading TEXT] [--intro TEXT ...]
Reads the #1292 matrix results (bench/s1292/run.sh, default bench/results/s1292) through table.py's loader.

One value only: tokens per second, at each context size. Two tables per quantization family:
- "Writing the answer": decode speed (tgN = 64 decode steps with N tokens already in the context).
- "Reading the prompt": prefill speed (ppN = a prompt of N tokens from an empty cache).
Rows are engine x backend; each engine shows its fastest checkpoint of the family (named under the engine).
A scenario is one backend at one context size: its engines are compared with each other (backends run on different
hardware, so they are never compared across). The fastest engine of a scenario is green, the slowest red, the ones in
between get a shade on the red -> yellow -> green scale by their tok/s between the two. Engines that cannot run
(vLLM has no Vulkan backend) or did not finish are grey with the reason.

Markdown cannot colour cells, so --md marks cells with squares (green / yellow / orange / red) and embeds the SVG tables of
--svg-dir (relative links) above them; --html is the stand-alone report with the colours."""
import argparse
import colorsys
import html
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402  (bench/s1292/table.py: load(), load_manifest(), split_engine(), ctx_label())

ENGINES = [("sharplight", "Sharplight"), ("llama", "llama.cpp"), ("vllm", "vLLM")]
BACKENDS = [("cuda", "CUDA"), ("vulkan", "Vulkan"), ("metal", "Metal")]
# Hardware of the hosts that ran the matrix; an unknown host is shown by its name.
HOST_HARDWARE = {
    "fedora-blackwell": "NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB)",
    "9031898e6dc8": "NVIDIA GeForce RTX 5090 (32 GB)",
    "fedora-ws": "NVIDIA GeForce RTX 4090 (24 GB)",
    "Mac-mini": "Apple M6 Mac mini (16 GB)",
}
CHECKPOINT_LABEL = {"q4_k_m": "Q4_K_M GGUF", "w4a16": "W4A16 (QAT)", "mlx-4bit": "MLX 4-bit", "q8_0": "Q8_0 GGUF",
                    "fp8": "FP8", "mlx-8bit": "MLX 8-bit", "nvfp4": "NVFP4", "nvfp4-gguf": "NVFP4 GGUF",
                    "mlx-nvfp4": "MLX NVFP4"}
FAMILY_TITLES = {"q4": "4-bit", "8bit": "8-bit", "nvfp4": "NVFP4 (4-bit floating point)"}
PHASES = [("tg", "Writing the answer", "tokens/sec generated, with N tokens already in the context"),
          ("pp", "Reading the prompt", "tokens/sec of prompt processing for a prompt of N tokens")]


def engine_id(engine, backend):
    """The matrix's engine id: vLLM on CUDA is plain `vllm`."""
    return "vllm" if (engine, backend) == ("vllm", "cuda") else f"{engine}-{backend}"


def rate(t):
    """Background colour of a cell at position t (0 = slowest, 1 = fastest) on a red -> yellow -> green scale."""
    light = (78 - 8 * (1 - abs(2 * t - 1))) / 100.0
    r, g, b = colorsys.hls_to_rgb(t / 3.0, light, 0.70)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def square(t):
    if t >= 1.0:
        return "🟩"
    if t <= 0.0:
        return "🟥"
    return "🟨" if t >= 0.5 else "🟧"


def short_reason(note):
    note = note or ""
    if "no Vulkan backend" in note:
        return "not available"
    if "does not fit" in note:
        return "out of memory"
    return note.split(":", 1)[0] or "no result"


def collect(data, status, manifest, model, family, phase):
    """Rows of one table: [{backend, engine, host, checkpoint, values {ctx: tok/s}, reasons {ctx: text}, note}] and the contexts."""
    ctxs = sorted({int(m[2:]) for (name, eng, host), vals in data.items()
                   if manifest.get(name, {}).get("model") == model for m in vals if m.startswith(phase)})
    rows = []
    for backend, _ in BACKENDS:
        hosts = sorted({k[2] for k in list(data) + list(status)
                        if table.split_engine(k[1])[1] == backend and manifest.get(k[0], {}).get("model") == model
                        and manifest[k[0]]["family"] == family})
        for host in hosts:
            for engine, _ in ENGINES:
                eng = engine_id(engine, backend)
                names = [n for n, info in manifest.items() if info["model"] == model and info["family"] == family]
                ran = [n for n in names if data.get((n, eng, host))]
                if not ran:
                    st = [status[(n, eng, host)] for n in names if (n, eng, host) in status]
                    if st:
                        rows.append({"backend": backend, "engine": engine, "host": host, "checkpoint": "",
                                     "values": {}, "reasons": {}, "note": short_reason(st[0][2]), "full": st[0][2]})
                    continue
                # The engine's fastest checkpoint of the family: highest geometric mean over this phase's contexts.
                def score(n):
                    vals = [v[0] for m, v in data[(n, eng, host)].items() if m.startswith(phase)]
                    prod = 1.0
                    for v in vals:
                        prod *= v
                    return (len(vals), prod ** (1.0 / len(vals)) if vals else 0.0)
                best = max(ran, key=score)
                vals = {int(m[2:]): v[0] for m, v in data[(best, eng, host)].items() if m.startswith(phase)}
                st = status.get((best, eng, host))
                reasons = {c: short_reason(st[2] if st else "") for c in ctxs if c not in vals}
                rows.append({"backend": backend, "engine": engine, "host": host,
                             "checkpoint": CHECKPOINT_LABEL.get(manifest[best]["row"], manifest[best]["row"]),
                             "values": vals, "reasons": reasons, "note": "", "full": st[2] if st and st[0] != "ok" else ""})
    # Position of every value inside its scenario (backend + host + context).
    for c in ctxs:
        groups = {}
        for r in rows:
            if c in r["values"]:
                groups.setdefault((r["backend"], r["host"]), []).append(r)
        for members in groups.values():
            vals = [r["values"][c] for r in members]
            lo, hi = min(vals), max(vals)
            for r in members:
                r.setdefault("pos", {})[c] = 1.0 if hi == lo else (r["values"][c] - lo) / (hi - lo)
    return rows, ctxs


def fmt(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:,.1f}"


def backend_label(rows, r):
    label = dict(BACKENDS)[r["backend"]]
    hosts = {x["host"] for x in rows if x["backend"] == r["backend"]}
    return label + (f" ({r['host']})" if len(hosts) > 1 else "")


def hardware_lines(rows):
    seen = {}
    for r in rows:
        seen.setdefault(r["host"], set()).add(dict(BACKENDS)[r["backend"]])
    order = [b for _, b in BACKENDS]
    return [f"{' / '.join(sorted(b, key=order.index))}: {HOST_HARDWARE.get(h, h)}" for h, b in seen.items()]


def html_table(rows, ctxs):
    out = ["<table><tr><th>Backend</th><th>Engine</th>" + "".join(f"<th>{table.ctx_label(c)}</th>" for c in ctxs) + "</tr>"]
    prev = None
    for r in rows:
        group = (r["backend"], r["host"])
        span = sum(1 for x in rows if (x["backend"], x["host"]) == group)
        cls = ' class="sep"' if prev is not None and prev != group else ""
        out.append(f"<tr{cls}>")
        if prev != group:
            out.append(f'<th rowspan="{span}" class="be">{html.escape(backend_label(rows, r))}</th>')
        prev = group
        sub = f'<br><span class="ck">{html.escape(r["checkpoint"])}</span>' if r["checkpoint"] else ""
        out.append(f'<td class="en">{dict(ENGINES)[r["engine"]]}{sub}</td>')
        if not r["values"]:
            out.append(f'<td class="na" colspan="{len(ctxs)}" title="{html.escape(r["full"])}">{html.escape(r["note"])}</td>')
        else:
            for c in ctxs:
                if c in r["values"]:
                    t = r["pos"][c]
                    bold = ' style="font-weight:700;background:{0}"'.format(rate(t)) if t >= 1.0 else f' style="background:{rate(t)}"'
                    out.append(f"<td{bold}>{fmt(r['values'][c])}</td>")
                else:
                    out.append(f'<td class="na" title="{html.escape(r["full"])}">{html.escape(r["reasons"].get(c, ""))}</td>')
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def svg_table(title, subtitle, rows, ctxs):
    """A stand-alone SVG of one table (GitHub renders SVG images in Markdown, but not cell colours)."""
    col0, col1, colw, rowh, headh, toph = 150, 170, 92, 34, 28, 52
    width = col0 + col1 + colw * len(ctxs) + 2
    height = toph + headh + rowh * len(rows) + 2
    e = html.escape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="13">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="4" y="18" font-size="15" font-weight="700" fill="#222">{e(title)}</text>',
           f'<text x="4" y="38" font-size="12" fill="#555">{e(subtitle)}</text>']
    y = toph
    out.append(f'<rect x="1" y="{y}" width="{width - 2}" height="{headh}" fill="#eeeeee" stroke="#cccccc"/>')
    out.append(f'<text x="8" y="{y + 18}" font-weight="700" fill="#222">Backend</text>')
    out.append(f'<text x="{col0 + 8}" y="{y + 18}" font-weight="700" fill="#222">Engine</text>')
    for i, c in enumerate(ctxs):
        x = col0 + col1 + colw * i
        out.append(f'<text x="{x + colw / 2}" y="{y + 18}" text-anchor="middle" font-weight="700" fill="#222">{e(table.ctx_label(c))}</text>')
    y += headh
    prev = None
    for r in rows:
        group = (r["backend"], r["host"])
        if prev != group:
            span = sum(1 for x in rows if (x["backend"], x["host"]) == group)
            out.append(f'<rect x="1" y="{y}" width="{col0 - 1}" height="{rowh * span}" fill="#f6f6f6" stroke="#cccccc"/>')
            out.append(f'<text x="8" y="{y + rowh * span / 2 + 5}" font-weight="700" fill="#222">{e(backend_label(rows, r))}</text>')
        prev = group
        out.append(f'<rect x="{col0}" y="{y}" width="{col1}" height="{rowh}" fill="#ffffff" stroke="#cccccc"/>')
        name = dict(ENGINES)[r["engine"]]
        if r["checkpoint"]:
            out.append(f'<text x="{col0 + 8}" y="{y + 15}" fill="#222">{e(name)}</text>'
                       f'<text x="{col0 + 8}" y="{y + 28}" font-size="10.5" fill="#777">{e(r["checkpoint"])}</text>')
        else:
            out.append(f'<text x="{col0 + 8}" y="{y + 21}" fill="#222">{e(name)}</text>')
        if not r["values"]:
            x = col0 + col1
            w = colw * len(ctxs)
            out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{rowh}" fill="#e6e6e6" stroke="#cccccc"/>'
                       f'<text x="{x + w / 2}" y="{y + 21}" text-anchor="middle" fill="#777" font-style="italic">{e(r["note"])}</text>')
        else:
            for i, c in enumerate(ctxs):
                x = col0 + col1 + colw * i
                if c in r["values"]:
                    t = r["pos"][c]
                    weight = ' font-weight="700"' if t >= 1.0 else ""
                    out.append(f'<rect x="{x}" y="{y}" width="{colw}" height="{rowh}" fill="{rate(t)}" stroke="#cccccc"/>'
                               f'<text x="{x + colw - 10}" y="{y + 21}" text-anchor="end"{weight} fill="#111">{e(fmt(r["values"][c]))}</text>')
                else:
                    out.append(f'<rect x="{x}" y="{y}" width="{colw}" height="{rowh}" fill="#e6e6e6" stroke="#cccccc"/>'
                               f'<text x="{x + colw / 2}" y="{y + 21}" text-anchor="middle" font-size="11" fill="#777" font-style="italic">'
                               f'{e(r["reasons"].get(c, ""))}</text>')
        y += rowh
    out.append("</svg>")
    return "\n".join(out) + "\n"


def md_table(rows, ctxs):
    out = ["| Backend | Engine | " + " | ".join(table.ctx_label(c) for c in ctxs) + " |",
           "|---|---|" + "---:|" * len(ctxs)]
    for r in rows:
        name = dict(ENGINES)[r["engine"]] + (f" · {r['checkpoint']}" if r["checkpoint"] else "")
        cells = []
        for c in ctxs:
            if c in r["values"]:
                t = r["pos"][c]
                v = fmt(r["values"][c])
                cells.append(f"{square(t)} **{v}**" if t >= 1.0 else f"{square(t)} {v}")
            else:
                cells.append(f"*{r['reasons'].get(c, '') or r['note']}*")
        out.append(f"| {backend_label(rows, r)} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


LEGEND = ("Each backend at each context size is one scenario: the fastest engine is green, the slowest red, the ones "
          "in between are shaded by their speed. Higher is better. Backends ran on different hardware, so compare engines "
          "within a backend, not backends with each other.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--model", default="e4b")
    ap.add_argument("--families", default="q4,8bit,nvfp4")
    ap.add_argument("--html")
    ap.add_argument("--md")
    ap.add_argument("--svg-dir", help="write one SVG per table here; --md links them relative to its own folder")
    ap.add_argument("--svg-prefix", default="", help="file name prefix of the SVGs")
    ap.add_argument("--date", default="", help="measurement date line for the report")
    ap.add_argument("--heading", help="first line of the Markdown (without '# '), e.g. the docs/benchmarks/<issue>.md title")
    ap.add_argument("--intro", action="append", default=[], help="a paragraph under the Markdown heading (repeatable)")
    a = ap.parse_args()
    dirs = a.dirs or [os.path.join(HERE, "..", "results", "s1292")]
    data, status, _ = table.load(dirs)
    manifest = table.load_manifest()
    model_title = table.MODEL_TITLES.get(a.model, a.model)
    sections = []  # (family, phase key, phase title, phase text, rows, ctxs)
    for family in a.families.split(","):
        for key, title, text in PHASES:
            rows, ctxs = collect(data, status, manifest, a.model, family, key)
            if rows and ctxs:
                sections.append((family, key, title, text, rows, ctxs))
    if not sections:
        sys.exit(f"no results for model {a.model} in {', '.join(dirs)}")
    hw = []
    for s in sections:
        for line in hardware_lines(s[4]):
            if line not in hw:
                hw.append(line)
    date = f" Measured {a.date}." if a.date else ""
    heading = f"{model_title}: Sharplight vs llama.cpp vs vLLM"

    svgs = {}
    if a.svg_dir:
        os.makedirs(a.svg_dir, exist_ok=True)
        for family, key, title, text, rows, ctxs in sections:
            fn = f"{a.svg_prefix}{a.model}-{family}-{key}.svg"
            svg = svg_table(f"{model_title}, {FAMILY_TITLES.get(family, family)}: {title}", text.replace("N tokens", "N (column) tokens"),
                            rows, ctxs)
            with open(os.path.join(a.svg_dir, fn), "w") as f:
                f.write(svg)
            svgs[(family, key)] = os.path.join(a.svg_dir, fn)

    if a.html:
        parts = ["<!doctype html><html><head><meta charset=utf-8>", f"<title>{html.escape(heading)}</title><style>",
                 "body{font:15px system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:2em auto;max-width:60em;color:#222;padding:0 1em}",
                 "table{border-collapse:collapse;margin:0.6em 0 1.6em}th,td{border:1px solid #ccc;padding:6px 12px}",
                 "th{background:#eee}td{text-align:right;font-variant-numeric:tabular-nums;min-width:5em}",
                 "th.be{background:#f6f6f6;text-align:left}td.en{text-align:left;background:#fff;min-width:9em}",
                 ".ck{color:#777;font-size:12px}td.na{background:#e6e6e6;color:#777;font-style:italic;text-align:center}",
                 "tr.sep>*{border-top:2px solid #999}.legend span{display:inline-block;padding:3px 10px;margin-right:4px}",
                 "p.small{color:#555;font-size:13px}</style></head><body>",
                 f"<h1>{html.escape(heading)}</h1>",
                 f"<p>Speed in <b>tokens per second</b> at different context sizes. {html.escape(LEGEND)}{html.escape(date)}</p>",
                 '<p class="legend">' + "".join(f'<span style="background:{rate(t)}">{lbl}</span>'
                                                for t, lbl in ((1.0, "fastest"), (0.75, ""), (0.5, ""), (0.25, ""), (0.0, "slowest")))
                 + "</p>",
                 "<p class=small>Hardware: " + html.escape("; ".join(hw)) + ".</p>"]
        current = None
        for family, key, title, text, rows, ctxs in sections:
            if family != current:
                parts.append(f"<h2>{html.escape(FAMILY_TITLES.get(family, family))}</h2>")
                current = family
            parts.append(f"<h3>{html.escape(title)}</h3><p class=small>{html.escape(text)}; columns = N.</p>")
            parts.append(html_table(rows, ctxs))
        parts.append("<p class=small>Each engine shows its fastest file of the quantization family (named under the engine). "
                     "Same settings for every engine: all layers on the GPU, flash attention, one request at a time, no "
                     "speculative decoding, no prompt cache. Writing = 64 generated tokens after N tokens of context; reading = "
                     "a prompt of N tokens. vLLM has no Vulkan backend; on Metal it is the vllm-metal plugin (MLX files). "
                     "Full numbers and protocol: bench/s1292/README.md.</p></body></html>")
        with open(a.html, "w") as f:
            f.write("\n".join(parts) + "\n")

    md = ([f"# {a.heading}", ""] if a.heading else []) + [p + "\n" for p in a.intro] + [f"Speed in **tokens per second** at different context sizes. {LEGEND}{date}", "",
          "Hardware: " + "; ".join(hw) + ".", ""]
    current = None
    for family, key, title, text, rows, ctxs in sections:
        if family != current:
            md += [f"## {FAMILY_TITLES.get(family, family)}", ""]
            current = family
        md += [f"### {title}", "", f"{text}; columns = N.", ""]
        if (family, key) in svgs and a.md:
            rel = os.path.relpath(svgs[(family, key)], os.path.dirname(os.path.abspath(a.md)))
            md += [f"![{model_title} {FAMILY_TITLES.get(family, family)}: {title}]({rel})", ""]
        md += [md_table(rows, ctxs), ""]
    md += ["🟩 fastest · 🟨 upper half · 🟧 lower half · 🟥 slowest of the scenario.", ""]
    text = "\n".join(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
