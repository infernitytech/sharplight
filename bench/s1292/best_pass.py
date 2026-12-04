#!/usr/bin/env python3
"""Merge two or more passes of bench/s1292/run.sh on one host: per engine and checkpoint, keep the pass whose points have the higher
geometric mean (prefill and decode at every context size), with all of that pass's files. #1293: a shared desktop GPU slowed parts of
one pass by up to 20 % with no trace in the per-point GPU samples; the faster pass of the same engine, build and protocol is the one
without the interference. The rule is the same for every engine, so it doesn't favour one.
usage: best_pass.py <dest host dir> <pass dir> [<pass dir> ...]
  Copies the chosen pass's result files (and logs) into dest. status.tsv / checkpoints.tsv / passes.tsv of dest are merged, not
  replaced (#1379): rows dest already has stay, and only the (name, engine) keys the passes measured are replaced, so a re-run of one
  row (ROWS=... ENGINES=...) can be merged into a full host folder. passes.tsv: name, engine, chosen pass, geometric mean per pass;
  its other lines (and `#` comments) stay as they are. A pass's `skipped` status lines (engines left out by ENGINES=...) never replace
  a line dest already has (#1383).
  A pass dir is either `<pass>/<host>` (the README layout; the pass is then labelled `<pass>`) or holds the files itself (labelled by
  its own name)."""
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


def is_skipped(line):
    """A status.tsv line run.sh writes for an engine it did not run (`name, engine, skipped, 0, note`).
    >>> is_skipped("e4b-q8\\tvllm\\tskipped\\t0\\tnot in ENGINES\\n"), is_skipped("e4b-q8\\tvllm\\tok\\t4/4\\t\\n")
    (True, False)
    """
    parts = line.rstrip("\n").split("\t")
    return len(parts) >= 3 and parts[2] == "skipped"


def tsv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                out[(parts[0], parts[1])] = line if line.endswith("\n") else line + "\n"
    return out


def main():
    dest, passes = sys.argv[1], sys.argv[2:]
    os.makedirs(dest, exist_ok=True)
    loaded = [table.load([p])[0] for p in passes]
    keys = sorted({(n, e) for data in loaded for (n, e, _h) in data})
    status = [tsv(os.path.join(p, "status.tsv")) for p in passes]
    ckpts = [tsv(os.path.join(p, "checkpoints.tsv")) for p in passes]
    merged_status = tsv(os.path.join(dest, "status.tsv"))
    merged_ckpts = tsv(os.path.join(dest, "checkpoints.tsv"))
    lines = {}
    for k in set().union(*status):
        # #1383: a pass run with ENGINES=<subset> writes `skipped / not in ENGINES` for the engines it left out (its fresh OUT_DIR has
        # no earlier line to keep); such a placeholder never replaces dest's line, and a measured line of another pass wins over it
        measured = [s[k] for s in status if k in s and not is_skipped(s[k])]
        if measured:
            merged_status[k] = measured[0]
        elif k not in merged_status:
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
        if (name, eng) in status[best] and not is_skipped(status[best][(name, eng)]):
            merged_status[(name, eng)] = status[best][(name, eng)]
        lines[(name, eng)] = "\t".join([name, eng, pass_label(passes[best], dest)] + [f"{s:.2f}" for s in scores]) + "\n"
    with open(os.path.join(dest, "status.tsv"), "w") as f:
        f.writelines(sorted(merged_status.values()))
    with open(os.path.join(dest, "checkpoints.tsv"), "w") as f:
        f.writelines(sorted(merged_ckpts.values()))
    write_passes(os.path.join(dest, "passes.tsv"), lines)


def pass_label(pass_dir, dest):
    """`<pass>/<host>` (the pass dir is named like dest's host folder) -> `<pass>`; otherwise the pass dir's own name.
    >>> pass_label("/tmp/s1343/pass1", "bench/results/s1292/fedora-blackwell")
    'pass1'
    >>> pass_label("/tmp/s/pass2/fedora-blackwell/", "bench/results/s1292/fedora-blackwell")
    'pass2'
    """
    own = os.path.basename(os.path.normpath(pass_dir))
    if own == os.path.basename(os.path.normpath(dest)):
        return os.path.basename(os.path.dirname(os.path.normpath(pass_dir))) or own
    return own


def write_passes(path, lines):
    """Replaces the lines of the keys in `lines` ((name, engine) -> line) in place, appends new keys, keeps every other line and
    comment, and widens the `# name` header to the most geomean columns of any line (earlier runs had 2-3 passes)."""
    HEADER = "# name\tengine\tchosen pass"
    old = open(path).readlines() if os.path.exists(path) else []
    out, seen = [], set()
    for line in old:
        parts = line.rstrip("\n").split("\t")
        key = (parts[0], parts[1]) if len(parts) >= 2 else None
        if key in lines:
            out.append(lines[key])
            seen.add(key)
        elif line.startswith(HEADER):
            out.append(None)  # rewritten below
        else:
            out.append(line if line.endswith("\n") else line + "\n")
    out += [lines[k] for k in sorted(lines) if k not in seen]
    width = max([len(l.rstrip("\n").split("\t")) - 3 for l in out if l and not l.startswith("#")] + [0])
    header = HEADER + "".join(f"\tgeomean pass {i + 1}" for i in range(width)) + "\n"
    if None in out:
        out[out.index(None)] = header
        out = [l for l in out if l is not None]
    else:
        out.insert(0, header)
    with open(path, "w") as f:
        f.writelines(out)


if __name__ == "__main__":
    main()
