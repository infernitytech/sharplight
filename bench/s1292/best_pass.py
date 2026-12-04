#!/usr/bin/env python3
"""Merge two or more passes of bench/s1292/run.sh on one host: per engine and checkpoint, keep the pass whose points have the higher
geometric mean (prefill and decode at every context size), with all of that pass's files. #1293: a shared desktop GPU slowed parts of
one pass by up to 20 % with no trace in the per-point GPU samples; the faster pass of the same engine, build and protocol is the one
without the interference. The rule is the same for every engine, so it doesn't favour one.
usage: best_pass.py <dest host dir> <pass dir> [<pass dir> ...]
  Copies the chosen pass's result files (and logs) into dest, merges status.tsv / checkpoints.tsv, writes dest/passes.tsv
  (name, engine, chosen pass, geometric mean per pass)."""
import glob
import math
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table  # noqa: E402


def files_of(d, eng, name):
    pats = {"sharplight": [f"{eng}_{name}.txt", f"{eng}_{name}_*.err"], "llama": [f"{eng}_{name}.jsonl", f"{eng}_{name}.log"],
            "vllm": [f"{eng}_{name}.json", f"{eng}_{name}.log"]}[eng.split("-")[0]]
    return [f for p in pats for f in glob.glob(os.path.join(d, p))
            if not (p.endswith("_*.err") and not os.path.basename(f)[len(f"{eng}_{name}_"):-4].isdigit())]


def tsv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                out[(parts[0], parts[1])] = line
    return out


def main():
    dest, passes = sys.argv[1], sys.argv[2:]
    os.makedirs(dest, exist_ok=True)
    loaded = [table.load([p])[0] for p in passes]
    keys = sorted({(n, e) for data in loaded for (n, e, _h) in data})
    status = [tsv(os.path.join(p, "status.tsv")) for p in passes]
    ckpts = [tsv(os.path.join(p, "checkpoints.tsv")) for p in passes]
    merged_status, merged_ckpts, lines = {}, {}, []
    for k in set().union(*status):
        merged_status[k] = next(s[k] for s in status if k in s)
    for k in set().union(*ckpts):
        merged_ckpts[k] = next(c[k] for c in ckpts if k in c)
    for name, eng in keys:
        scores = []
        for data in loaded:
            vals = [v for (n, e, _h), m in data.items() if (n, e) == (name, eng) for v, _sd in m.values() if v]
            full = len(vals) == max(len([1 for (n, e, _h), m in d.items() if (n, e) == (name, eng) for _ in m]) for d in loaded)
            scores.append(math.exp(sum(map(math.log, vals)) / len(vals)) if vals and full else 0.0)
        best = max(range(len(passes)), key=lambda i: scores[i])
        for f in files_of(dest, eng, name):
            os.remove(f)
        for f in files_of(passes[best], eng, name):
            if os.path.abspath(os.path.dirname(f)) != os.path.abspath(dest):
                shutil.copy2(f, dest)
        if (name, eng) in status[best]:
            merged_status[(name, eng)] = status[best][(name, eng)]
        lines.append("\t".join([name, eng, os.path.basename(os.path.dirname(os.path.normpath(passes[best]))) or passes[best]]
                               + [f"{s:.2f}" for s in scores]))
    with open(os.path.join(dest, "status.tsv"), "w") as f:
        f.writelines(sorted(merged_status.values()))
    with open(os.path.join(dest, "checkpoints.tsv"), "w") as f:
        f.writelines(sorted(merged_ckpts.values()))
    with open(os.path.join(dest, "passes.tsv"), "w") as f:
        f.write("# name\tengine\tchosen pass\t" + "\t".join(f"geomean pass {i + 1}" for i in range(len(passes))) + "\n")
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
