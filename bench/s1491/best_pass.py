#!/usr/bin/env python3
"""Merges two or more passes of matrix.py (one host) as bench/s1292/best_pass.py does for the LLM matrix: per model x precision x
engine the pass with the most gate-passing cells and, among those, the higher geometric mean of images/s over the batches. The chosen
pass's cells (status line + cells/*.json) go into the output folder; passes.tsv lists every pass's geometric mean and the choice.
usage: best_pass.py <out dir> <pass dir> <pass dir> [...]
A pass is labelled by its parent folder for the <pass>/<host> layout of run.sh, else by its own name. Rows no pass measured keep their
lines in the output's status.tsv, so a re-run of a subset can be merged into the full folder."""
import math
import os
import shutil
import sys

HEAD = "model\tprecision\tengine\tbatch\tstatus\timages_per_s\tmedian_ms\tp90_ms\tnote\n"


def read_status(d):
    path = os.path.join(d, "status.tsv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [ln.rstrip("\n").split("\t") for ln in f if ln.strip() and not ln.startswith("model\t")]


def label(d):
    d = os.path.normpath(d)
    parent = os.path.basename(os.path.dirname(d))
    return parent if parent.startswith("pass") else os.path.basename(d)


def score(rows):
    """(cells ok, geometric mean of images/s over the ok cells)."""
    ok = [float(r[5]) for r in rows if r[4] == "ok" and r[5]]
    return len(ok), math.exp(sum(map(math.log, ok)) / len(ok)) if ok else 0.0


def merge(out, passes):
    groups = {}
    for d in passes:
        for r in read_status(d):
            groups.setdefault(tuple(r[:3]), {}).setdefault(d, []).append(r)
    chosen = {}
    lines = ["model\tprecision\tengine\t" + "\t".join(label(d) for d in passes) + "\tchosen\n"]
    for key in sorted(groups):
        by = groups[key]
        best = max(by, key=lambda d: score(by[d]))
        chosen[key] = (best, by[best])
        lines.append("\t".join(key) + "\t" + "\t".join(f"{score(by[d])[1]:.1f}" if d in by else "" for d in passes)
                     + f"\t{label(best)}\n")
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    keep = [r for r in read_status(out) if tuple(r[:3]) not in chosen]
    rows = keep + [r for _, rs in chosen.values() for r in rs]
    for (model, precision, engine), (d, rs) in chosen.items():
        for r in rs:
            for ext in (".json", ".log"):
                src = os.path.join(d, "cells", f"{engine}_{model}-{precision}_b{r[3]}{ext}")
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(out, "cells", os.path.basename(src)))
    rows.sort(key=lambda r: (r[0], r[1], r[2], int(r[3])))
    with open(os.path.join(out, "status.tsv"), "w") as f:
        f.write(HEAD)
        f.writelines("\t".join(r) + "\n" for r in rows)
    with open(os.path.join(out, "passes.tsv"), "w") as f:
        f.writelines(lines)
    for d in passes:
        env = os.path.join(d, "env.txt")
        if os.path.exists(env):
            shutil.copy(env, os.path.join(out, f"env-{label(d)}.txt"))
    return chosen


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    chosen = merge(sys.argv[1], sys.argv[2:])
    print(f"merged {len(chosen)} model x precision x engine rows into {sys.argv[1]}")


if __name__ == "__main__":
    main()
