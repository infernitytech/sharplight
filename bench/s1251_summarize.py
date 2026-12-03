#!/usr/bin/env python3
"""Summary tables of the #1251 context matrix (bench/s1251_matrix.sh). usage: s1251_summarize.py <results dir> [...]

Reads sharplight-<provider>_<name>.txt, llama-<backend>_<name>.jsonl and vllm_<name>.json and prints one markdown table per
model name: rows ppN / tgN, columns the engines found, then Sharplight / reference ratios for each backend pair
(sharplight-cuda / llama-cuda, sharplight-vulkan / llama-vulkan, sharplight-metal / llama-metal, sharplight-cuda / vllm).
Values are tok/s, llama-bench's statistic everywhere: mean (± sample standard deviation) of the runs for Sharplight and
llama.cpp, the median for vLLM. Names that share a checkpoint across engines (27b-nvfp4 for Sharplight and vLLM) line up."""
import glob
import json
import os
import re
import sys
from collections import defaultdict

ENGINES = ["sharplight-cuda", "llama-cuda", "vllm", "sharplight-vulkan", "llama-vulkan", "sharplight-metal", "llama-metal"]
PAIRS = [("sharplight-cuda", "llama-cuda"), ("sharplight-vulkan", "llama-vulkan"), ("sharplight-metal", "llama-metal"),
         ("sharplight-cuda", "vllm")]
LINE = re.compile(r"^\[N=(\d+)\] prefill .*per run: prefill ([\d.]+) ± ([\d.]+) tok/s of \d+, decode ([\d.]+) ± ([\d.]+) tok/s")


def load(dirs):
    data = defaultdict(lambda: defaultdict(dict))  # name -> engine -> metric -> (value, sd)
    for d in dirs:
        for f in glob.glob(os.path.join(d, "sharplight-*_*.txt")):
            eng, name = os.path.basename(f)[:-4].split("_", 1)
            for line in open(f):
                m = LINE.match(line)
                if m:
                    n = int(m.group(1))
                    data[name][eng][f"pp{n}"] = (float(m.group(2)), float(m.group(3)))
                    data[name][eng][f"tg{n}"] = (float(m.group(4)), float(m.group(5)))
        for f in glob.glob(os.path.join(d, "llama-*_*.jsonl")):
            eng, name = os.path.basename(f)[:-6].split("_", 1)
            for line in open(f):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                r = json.loads(line)
                if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
                    key = f"pp{r['n_prompt']}"
                elif r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
                    key = f"tg{r.get('n_depth', 0)}"
                else:
                    continue
                data[name][eng][key] = (r["avg_ts"], r.get("stddev_ts", 0.0))
        for f in glob.glob(os.path.join(d, "vllm_*.json")):
            name = os.path.basename(f)[5:-5]
            r = json.load(open(f))
            for key, v in r.get("results", {}).items():
                data[name]["vllm"][key] = (v["tok_s_median"], None)
    return data


def metric_order(key):
    return (0 if key.startswith("pp") else 1, int(key[2:]))


def fmt(v):
    if v is None:
        return ""
    value, sd = v
    digits = 0 if value >= 100 else 1
    return f"{value:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd else "")


def main():
    dirs = sys.argv[1:] or [os.path.join(os.path.dirname(__file__), "results", "s1251")]
    data = load(dirs)
    for name in sorted(data):
        engines = [e for e in ENGINES if e in data[name]]
        pairs = [p for p in PAIRS if p[0] in engines and p[1] in engines]
        metrics = sorted({k for e in engines for k in data[name][e]}, key=metric_order)
        print(f"\n### {name}\n")
        head = ["test"] + engines + [f"{a.split('-')[1] if a != 'sharplight-cuda' or b != 'vllm' else 'cuda'} SL / {b.split('-')[0]}" for a, b in pairs]
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|")
        for k in metrics:
            row = [k] + [fmt(data[name][e].get(k)) for e in engines]
            for a, b in pairs:
                va, vb = data[name][a].get(k), data[name][b].get(k)
                row.append(f"**{va[0] / vb[0]:.2f}x**" if va and vb else "")
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
