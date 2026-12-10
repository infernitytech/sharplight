#!/usr/bin/env python3
"""Result tables of the #1292 benchmark matrix (bench/s1292/run.sh). usage:
  table.py [results dir ...] [--md out.md] [--html out.html] [--csv out.csv] [--summary] [--note TEXT ...]
Each results dir is a host folder (bench/results/s1292/<host>) or a folder of host folders (default: bench/results/s1292).

One table per model and family (4-bit / 8-bit / NVFP4). Rows: checkpoint x engine x backend (and the host when several hosts
ran the same engine); columns: prefill tok/s (ppN) and decode tok/s (tgN) per context size N. A Sharplight cell carries its
ratio to the reference that ran the same checkpoint on the same backend (llama.cpp for GGUFs, vLLM for safetensors); on Metal
vllm-metal runs MLX files, so Sharplight's GGUF of the same bit width stands against it (MLX_PAIRS). Engines that did not
produce a number appear with their status from status.tsv (n/a, fail, partial) and the first error line.
--summary (#1295) puts a summary on top of the Markdown and HTML: per model, family and backend, Sharplight's fastest checkpoint
of the family against the fastest reference engine (llama.cpp or vLLM, any checkpoint of the family) on the same backend and host,
at every context size. --note adds a line under the summary (caveats such as stale rows).
Values: llama-bench's statistic, mean (± sd) of the runs for Sharplight and llama.cpp, the median for vLLM (§364)."""
import argparse
import csv
import glob
import html
import io
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_TITLES = {"qwen27b": "Qwen3.8-27B (dense)", "e4b": "Gemma 4 E4B-it", "qwen4": "Qwen4-35B-A3B (MoE)"}
FAMILY_TITLES = {"q4": "4-bit", "8bit": "8-bit (Q8_0 / FP8)", "nvfp4": "NVFP4"}
ENGINE_ORDER = ["sharplight-cuda", "llama-cuda", "vllm", "sharplight-vulkan", "llama-vulkan", "vllm-vulkan",
                "sharplight-metal", "llama-metal", "vllm-metal"]
ENGINE_LABEL = {"sharplight": "Sharplight", "llama": "llama.cpp", "vllm": "vLLM"}
BACKEND_LABEL = {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "Metal"}
MLX_PAIRS = {"mlx-4bit": "q4_k_m", "mlx-8bit": "q8_0", "mlx-nvfp4": "nvfp4-gguf"}
LINE = re.compile(r"^\[N=(\d+)\] prefill .*per run: prefill ([\d.]+) ± ([\d.]+) tok/s of \d+, decode ([\d.]+) ± ([\d.]+) tok/s")


def split_engine(eng):
    """(engine family, backend) of an engine id: vllm is vLLM on CUDA."""
    if eng == "vllm":
        return "vllm", "cuda"
    fam, backend = eng.split("-", 1)
    return fam, backend


def load_manifest():
    rows = {}
    for line in open(os.path.join(HERE, "models.tsv")):
        if line.startswith("#") or not line.strip():
            continue
        model, family, row, fmt, repo, file, engines = line.rstrip("\n").split("\t")
        rows[f"{model}-{row}"] = {"model": model, "family": family, "row": row, "format": fmt, "repo": repo,
                                  "file": "" if file == "-" else file}
    return rows


def host_dirs(dirs):
    out = []
    for d in dirs:
        if os.path.exists(os.path.join(d, "status.tsv")) or glob.glob(os.path.join(d, "*_*.*")):
            out.append(d)
        else:
            out.extend(sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)))
    return out


def load(dirs):
    data = defaultdict(dict)  # (name, engine, host) -> metric -> (value, sd)
    status = {}  # (name, engine, host) -> (status, points, note)
    ckpts = {}  # (name, engine, host) -> (repo, file) from the host's checkpoints.tsv (the manifest when missing)
    for d in host_dirs(dirs):
        host = os.path.basename(os.path.normpath(d))
        for f in glob.glob(os.path.join(d, "sharplight-*_*.txt")):
            eng, name = os.path.basename(f)[:-4].split("_", 1)
            for line in open(f):
                m = LINE.match(line)
                if m:
                    n = int(m.group(1))
                    data[(name, eng, host)][f"pp{n}"] = (float(m.group(2)), float(m.group(3)))
                    data[(name, eng, host)][f"tg{n}"] = (float(m.group(4)), float(m.group(5)))
        for f in glob.glob(os.path.join(d, "llama-*_*.jsonl")):
            eng, name = os.path.basename(f)[:-6].split("_", 1)
            for line in open(f):
                if not line.startswith("{"):
                    continue
                r = json.loads(line)
                if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
                    key = f"pp{r['n_prompt']}"
                elif r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
                    key = f"tg{r.get('n_depth', 0)}"
                else:
                    continue
                data[(name, eng, host)][key] = (r["avg_ts"], r.get("stddev_ts", 0.0))
        for f in glob.glob(os.path.join(d, "vllm*_*.json")):
            eng, name = os.path.basename(f)[:-5].split("_", 1)
            for key, v in json.load(open(f)).get("results", {}).items():
                data[(name, eng, host)][key] = (v["tok_s_median"], None)
        cf = os.path.join(d, "checkpoints.tsv")
        if os.path.exists(cf):
            for line in open(cf):
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4 and parts[0]:
                    ckpts[(parts[0], parts[1], host)] = (parts[2], "" if parts[3] == "-" else parts[3])
        sf = os.path.join(d, "status.tsv")
        if os.path.exists(sf):
            for line in open(sf):
                parts = line.rstrip("\n").split("\t") + ["", "", ""]
                if len(parts) >= 4 and parts[0]:
                    status[(parts[0], parts[1], host)] = (parts[2], parts[3], parts[4])
    return data, status, ckpts


def metric_key(k):
    return (0 if k.startswith("pp") else 1, int(k[2:]))


def ctx_label(n):
    """512, 4K, 32K; a model-maximum point (#2825: trained context minus the 128 decode tokens) as "128K-128"."""
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    if n >= 1024 and (n + 128) % 1024 == 0:
        return f"{(n + 128) // 1024}K-128"
    return str(n)


def fmt(v):
    if v is None:
        return ""
    value, sd = v
    digits = 0 if value >= 100 else 1
    return f"{value:,.{digits}f}" + (f" ± {sd:,.{digits}f}" if sd else "")


def build(data, status, manifest, ckpts=None):
    """[(title, header, rows, notes)] with rows as lists of cell dicts {text, ratio}; plus the long-form records for CSV."""
    keys = set(data) | set(status)
    ckpts = ckpts or {}

    def source(name, eng, host):
        info = manifest[name]
        return ckpts.get((name, eng, host), (info["repo"], info["file"]))

    engine_hosts = defaultdict(set)
    for name, eng, host in keys:
        engine_hosts[eng].add(host)
    groups = defaultdict(list)
    for key in keys:
        name = key[0]
        if name in manifest:
            groups[(manifest[name]["model"], manifest[name]["family"])].append(key)
    model_order = list(MODEL_TITLES)
    family_order = list(FAMILY_TITLES)
    tables, records = [], []
    for (model, family) in sorted(groups, key=lambda g: (model_order.index(g[0]) if g[0] in model_order else 99,
                                                         family_order.index(g[1]) if g[1] in family_order else 99)):
        gkeys = groups[(model, family)]
        metrics = sorted({m for k in gkeys for m in data.get(k, {})}, key=metric_key)
        row_order = [n for n in manifest if n in {k[0] for k in gkeys}]
        gkeys.sort(key=lambda k: (ENGINE_ORDER.index(k[1]) if k[1] in ENGINE_ORDER else 99, row_order.index(k[0]), k[2]))
        header = ["backend", "engine", "checkpoint"] + [f"{m[:2]} {ctx_label(int(m[2:]))}" for m in metrics] + ["note"]
        rows, notes = [], []
        for name, eng, host in gkeys:
            fam, backend = split_engine(eng)
            info = manifest[name]
            label = ENGINE_LABEL.get(fam, fam) + (f" ({host})" if len(engine_hosts[eng]) > 1 else "")
            ckpt = f"{info['row']}"
            ref = None
            if fam == "sharplight":
                if info["format"] == "gguf":
                    ref = (name, f"llama-{backend}", host)
                    mlx = [r for r, g in MLX_PAIRS.items() if g == info["row"]]
                    if backend == "metal" and mlx and (f"{model}-{mlx[0]}", "vllm-metal", host) in data:
                        ref = ref if ref in data else (f"{model}-{mlx[0]}", "vllm-metal", host)
                elif info["format"] == "hf" and backend == "cuda":
                    ref = (name, "vllm", host)
            ref_data = data.get(ref) if ref else None
            cells = []
            for m in metrics:
                v = data.get((name, eng, host), {}).get(m)
                text = fmt(v)
                ratio = None
                if v and ref_data and ref_data.get(m):
                    ratio = v[0] / ref_data[m][0]
                    text += f" ({ratio:.2f}×)"
                cells.append({"text": text, "ratio": ratio})
                if v:
                    records.append({"model": model, "family": family, "row": name.split("-", 1)[1], "engine": fam,
                                    "backend": backend, "host": host, "repo": source(name, eng, host)[0], "file": source(name, eng, host)[1],
                                    "metric": m[:2], "ctx": int(m[2:]), "tok_s": round(v[0], 2),
                                    "sd": round(v[1], 2) if v[1] else "", "ratio": round(ratio, 3) if ratio else "",
                                    "ref": ref[1] if ratio else ""})
            st = status.get((name, eng, host))
            note = ""
            if st and st[0] != "ok":
                note = st[0] + (f" ({st[1]})" if st[0] == "partial" else "") + (f": {st[2]}" if st[2] else "")
            if not data.get((name, eng, host)) and (not st or st[0] == "skipped"):
                continue
            rows.append([{"text": BACKEND_LABEL.get(backend, backend)}, {"text": label}, {"text": ckpt}] + cells
                        + [{"text": note}])
        used = sorted({k[0] for k in gkeys}, key=row_order.index)
        for n in used:
            info = manifest[n]
            by_src = defaultdict(set)
            for k in gkeys:
                if k[0] == n:
                    by_src[source(*k)].add(k[2])
            texts = [f"{repo}" + (f" / {file}" if file else "") + (f" ({', '.join(sorted(h))})" if len(by_src) > 1 else "")
                     for (repo, file), h in sorted(by_src.items())]
            notes.append(f"`{info['row']}`: " + "; ".join(texts) + (" (different files per host)" if len(by_src) > 1 else ""))
        title = f"{MODEL_TITLES.get(model, model)}: {FAMILY_TITLES.get(family, family)}"
        tables.append((title, header, rows, notes))
    return tables, records


def summary(data, manifest):
    """Per model: rows (family, backend, host) with one cell per metric, Sharplight's best of the family / the best reference.
    Returns [(title, header, rows)] with cells {text, ratio, title}."""
    metrics = defaultdict(set)
    best = defaultdict(dict)  # (model, family, backend, host, side) -> metric -> (value, engine label, checkpoint)
    engine_hosts = defaultdict(set)
    for (name, eng, host) in data:
        engine_hosts[split_engine(eng)[1]].add(host)
    for (name, eng, host), vals in data.items():
        if name not in manifest:
            continue
        info = manifest[name]
        fam, backend = split_engine(eng)
        side = "sl" if fam == "sharplight" else "ref"
        slot = best[(info["model"], info["family"], backend, host, side)]
        for m, v in vals.items():
            metrics[info["model"]].add(m)
            if m not in slot or v[0] > slot[m][0]:
                slot[m] = (v[0], ENGINE_LABEL.get(fam, fam), info["row"])
    model_order = list(MODEL_TITLES)
    family_order = list(FAMILY_TITLES)
    backend_order = list(BACKEND_LABEL)
    out = []
    for model in sorted(metrics, key=lambda x: model_order.index(x) if x in model_order else 99):
        ms = sorted(metrics[model], key=metric_key)
        header = ["family", "backend"] + [f"{m[:2]} {ctx_label(int(m[2:]))}" for m in ms]
        groups = sorted({k[1:4] for k in best if k[0] == model and k[4] == "sl"},
                        key=lambda g: (family_order.index(g[0]) if g[0] in family_order else 99,
                                       backend_order.index(g[1]) if g[1] in backend_order else 99, g[2]))
        rows = []
        for family, backend, host in groups:
            sl = best[(model, family, backend, host, "sl")]
            ref = best.get((model, family, backend, host, "ref"), {})
            label = BACKEND_LABEL.get(backend, backend) + (f" ({host})" if len(engine_hosts[backend]) > 1 else "")
            cells = []
            for m in ms:
                if m not in sl:
                    cells.append({"text": "–", "title": "no Sharplight value"})
                elif m not in ref:
                    cells.append({"text": "no ref.", "title": f"Sharplight {sl[m][2]} {sl[m][0]:,.1f} tok/s; no reference engine ran"})
                else:
                    r = sl[m][0] / ref[m][0]
                    cells.append({"text": f"{r:.2f}× {ref[m][1]}", "ratio": r,
                                  "title": f"Sharplight {sl[m][2]} {sl[m][0]:,.1f} / {ref[m][1]} {ref[m][2]} {ref[m][0]:,.1f} tok/s"})
            rows.append([{"text": FAMILY_TITLES.get(family, family)}, {"text": label}] + cells)
        out.append((MODEL_TITLES.get(model, model), header, rows))
    return out


SUMMARY_TEXT = ("Sharplight's fastest checkpoint of each family against the fastest reference engine on the same backend "
                "(llama.cpp or vLLM, any checkpoint of the family: GGUF, safetensors or MLX), tok/s ratio per context size; "
                ">1 = Sharplight faster. The reference named in each cell is the faster one. The tables below have the "
                "same-file ratios.")


def markdown(tables, summ=None, notes=()):
    out = io.StringIO()
    if summ:
        out.write("## Summary: Sharplight / best reference\n\n" + SUMMARY_TEXT + "\n")
        for title, header, rows in summ:
            out.write(f"\n### {title}\n\n| " + " | ".join(header) + " |\n|" + "|".join(["---"] * 2 + ["---:"] * (len(header) - 2))
                      + "|\n")
            for r in rows:
                out.write("| " + " | ".join(c["text"] for c in r) + " |\n")
        if notes:
            out.write("\n" + "".join(f"- {n}\n" for n in notes))
        out.write("\n## Tables\n\n")
    out.write("Values in tok/s (ppN = prefill of N tokens, tgN = decode at depth N); (x.xx×) = Sharplight / the reference on the "
              "same checkpoint and backend (llama.cpp for GGUFs, vLLM for safetensors, vllm-metal's MLX file of the same bits "
              "on Metal).\n")
    for title, header, rows, notes in tables:
        out.write(f"\n### {title}\n\n| " + " | ".join(header) + " |\n|" + "|".join(
            ["---"] * 3 + ["---:"] * (len(header) - 4) + ["---"]) + "|\n")
        for r in rows:
            out.write("| " + " | ".join(c["text"].replace("|", "/") for c in r) + " |\n")
        out.write("\nCheckpoints: " + "; ".join(notes) + "\n")
    return out.getvalue()


def html_page(tables, hosts, summ=None, notes=()):
    def cls(c):
        if c.get("ratio") is None:
            return ""
        return ' class="win"' if c["ratio"] >= 1.0 else ' class="loss"'

    parts = ["<!doctype html><meta charset=utf-8><title>Sharplight benchmark matrix (#1292)</title><style>",
             "body{font:14px system-ui,sans-serif;margin:2em;color:#222}table{border-collapse:collapse;margin:0.5em 0 0.3em}",
             "th,td{border:1px solid #ccc;padding:3px 8px}td{text-align:right;white-space:nowrap}",
             "td:nth-child(-n+3),td:last-child{text-align:left}td:last-child{white-space:normal;color:#666;font-size:12px;max-width:28em}",
             "th{background:#f2f2f2}.win{background:#e3f4e3}.loss{background:#fbe5e5}p.ck{color:#555;font-size:12px}",
             "table.sum td{text-align:right;color:inherit;font-size:inherit;white-space:nowrap}table.sum td:nth-child(-n+2){text-align:left}</style>",
             "<h1>Sharplight benchmark matrix (#1292)</h1>",
             f"<p>Hosts: {html.escape(', '.join(hosts))}. tok/s; ppN = prefill of N random tokens from an empty cache (2,048 rows "
             "per pass), tgN = 64 decode steps at depth N; (x.xx×) = Sharplight / the reference on the same checkpoint and "
             "backend: green = Sharplight faster, red = slower. Protocol: bench/s1251_matrix.sh (docs/benchmarks.md §364).</p>"]
    if summ:
        parts.append(f"<h2>Summary: Sharplight / best reference</h2><p>{html.escape(SUMMARY_TEXT)} Hover a cell for the values.</p>")
        for title, header, rows in summ:
            parts.append(f"<h3>{html.escape(title)}</h3><table class=sum><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header)
                         + "</tr>")
            for r in rows:
                parts.append("<tr>" + "".join(
                    f"<td{cls(c)}" + (f' title="{html.escape(c["title"])}"' if c.get("title") else "")
                    + f">{html.escape(c['text'])}</td>" for c in r) + "</tr>")
            parts.append("</table>")
        if notes:
            parts.append("<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in notes) + "</ul>")
        parts.append("<h2>Tables</h2>")
    for title, header, rows, notes in tables:
        parts.append(f"<h2>{html.escape(title)}</h2><table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr>")
        for r in rows:
            parts.append("<tr>" + "".join(f"<td{cls(c)}>{html.escape(c['text'])}</td>" for c in r) + "</tr>")
        parts.append("</table><p class=ck>" + html.escape("; ".join(n.replace("`", "") for n in notes)) + "</p>")
    return "\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--md")
    ap.add_argument("--html")
    ap.add_argument("--csv")
    ap.add_argument("--summary", action="store_true", help="summary on top: Sharplight / the best reference per backend")
    ap.add_argument("--note", action="append", default=[], help="a line under the summary (repeatable)")
    a = ap.parse_args()
    dirs = a.dirs or [os.path.join(HERE, "..", "results", "s1292")]
    data, status, ckpts = load(dirs)
    tables, records = build(data, status, load_manifest(), ckpts)
    summ = summary(data, load_manifest()) if a.summary else None
    md = markdown(tables, summ, a.note)
    if a.md:
        open(a.md, "w").write(md)
    else:
        sys.stdout.write(md)
    if a.html:
        hosts = sorted({os.path.basename(os.path.normpath(d)) for d in host_dirs(dirs)})
        open(a.html, "w").write(html_page(tables, hosts, summ, a.note))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "family", "row", "engine", "backend", "host", "repo", "file", "metric",
                                              "ctx", "tok_s", "sd", "ratio", "ref"])
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
