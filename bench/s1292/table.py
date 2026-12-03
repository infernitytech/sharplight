#!/usr/bin/env python3
"""Result tables of the #1292 benchmark matrix (bench/s1292/run.sh). usage:
  table.py [results dir ...] [--md out.md] [--html out.html] [--csv out.csv]
Each results dir is a host folder (bench/results/s1292/<host>) or a folder of host folders (default: bench/results/s1292).

One table per model and family (4-bit / 8-bit / NVFP4). Rows: checkpoint x engine x backend (and the host when several hosts
ran the same engine); columns: prefill tok/s (ppN) and decode tok/s (tgN) per context size N. A Sharplight cell carries its
ratio to the reference that ran the same checkpoint on the same backend (llama.cpp for GGUFs, vLLM for safetensors); on Metal
vllm-metal runs MLX files, so Sharplight's GGUF of the same bit width stands against it (MLX_PAIRS). Engines that did not
produce a number appear with their status from status.tsv (n/a, fail, partial) and the first error line.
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
MODEL_TITLES = {"qwen27b": "Qwen3.8-27B (dense)", "e4b": "Gemma 4 E4B-it"}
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
        sf = os.path.join(d, "status.tsv")
        if os.path.exists(sf):
            for line in open(sf):
                parts = line.rstrip("\n").split("\t") + ["", "", ""]
                if len(parts) >= 4 and parts[0]:
                    status[(parts[0], parts[1], host)] = (parts[2], parts[3], parts[4])
    return data, status


def metric_key(k):
    return (0 if k.startswith("pp") else 1, int(k[2:]))


def ctx_label(n):
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else str(n)


def fmt(v):
    if v is None:
        return ""
    value, sd = v
    digits = 0 if value >= 100 else 1
    return f"{value:,.{digits}f}" + (f" ± {sd:,.{digits}f}" if sd else "")


def build(data, status, manifest):
    """[(title, header, rows, notes)] with rows as lists of cell dicts {text, ratio}; plus the long-form records for CSV."""
    keys = set(data) | set(status)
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
                                    "backend": backend, "host": host, "repo": info["repo"], "file": info["file"],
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
            notes.append(f"`{info['row']}`: {info['repo']}" + (f" / {info['file']}" if info["file"] else ""))
        title = f"{MODEL_TITLES.get(model, model)}: {FAMILY_TITLES.get(family, family)}"
        tables.append((title, header, rows, notes))
    return tables, records


def markdown(tables):
    out = io.StringIO()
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


def html_page(tables, hosts):
    def cls(c):
        if c.get("ratio") is None:
            return ""
        return ' class="win"' if c["ratio"] >= 1.0 else ' class="loss"'

    parts = ["<!doctype html><meta charset=utf-8><title>Sharplight benchmark matrix (#1292)</title><style>",
             "body{font:14px system-ui,sans-serif;margin:2em;color:#222}table{border-collapse:collapse;margin:0.5em 0 0.3em}",
             "th,td{border:1px solid #ccc;padding:3px 8px}td{text-align:right;white-space:nowrap}",
             "td:nth-child(-n+3),td:last-child{text-align:left}td:last-child{white-space:normal;color:#666;font-size:12px;max-width:28em}",
             "th{background:#f2f2f2}.win{background:#e3f4e3}.loss{background:#fbe5e5}p.ck{color:#555;font-size:12px}</style>",
             "<h1>Sharplight benchmark matrix (#1292)</h1>",
             f"<p>Hosts: {html.escape(', '.join(hosts))}. tok/s; ppN = prefill of N random tokens from an empty cache (2,048 rows "
             "per pass), tgN = 64 decode steps at depth N; (x.xx×) = Sharplight / the reference on the same checkpoint and "
             "backend: green = Sharplight faster, red = slower. Protocol: bench/s1251_matrix.sh (docs/benchmarks.md §364).</p>"]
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
    a = ap.parse_args()
    dirs = a.dirs or [os.path.join(HERE, "..", "results", "s1292")]
    data, status = load(dirs)
    tables, records = build(data, status, load_manifest())
    md = markdown(tables)
    if a.md:
        open(a.md, "w").write(md)
    else:
        sys.stdout.write(md)
    if a.html:
        hosts = sorted({os.path.basename(os.path.normpath(d)) for d in host_dirs(dirs)})
        open(a.html, "w").write(html_page(tables, hosts))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "family", "row", "engine", "backend", "host", "repo", "file", "metric",
                                              "ctx", "tok_s", "sd", "ratio", "ref"])
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
