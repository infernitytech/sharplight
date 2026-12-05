#!/usr/bin/env python3
"""Audit CUDA C++ kernel dumps for warp-collective MMAs that ptxas placed under a per-lane branch (#1274, #1322).

ptxas may sink the last `mma.sync` of an accumulator fragment into a branch whose body is the accumulators' only reader (a store guarded
by `if (row >= T) continue;`). Where the lanes of a warp split there, each half-warp runs its own copy of the warp-collective MMA:
wrong products only on partial tiles, nondeterministic, sanitizers clean (docs/notes/cuda.md, "Never branch on a per-lane condition").

Input: one or more `SHARPLIGHT_DUMP_KERNELS` directories (the `.cu` files: kernel source with its headers and macros). Each `.cu` is built
with nvcc for sm_120f (`--arch` to change) and its SASS is scanned per function:

  mma        MMA instructions (HMMA / IMMA / QMMA / OMMA / ...)
  warpsync   WARPSYNC instructions (ptxas adds them before MMAs it cannot prove to run on the whole warp)
  pred       MMAs with a guard predicate (`@P0 HMMA`; fine when the predicate is warp-uniform, e.g. a per-warp fragment count)
  cond       MMAs between a forward branch on a per-lane predicate (`@P BRA`, not `BRA.U` / `UP` / `PT` / a predicate from `VOTE`) and its target, or in a `BSSY`
             region (ptxas wraps loop bodies holding a lane-0 barrier arrive in one; harmless)
  cond+st    MMAs in such a branch region (not BSSY) that holds no loop and holds a global store: the #1274 shape, an MMA
             sunk into the store's branch

`cond` alone is a pointer for manual reading (a loop guard on a warp-uniform value in a vector register looks the same); `cond+st` > 0 is
almost certainly the bug. Exit code 1 when any function has `cond+st` > 0.

Slang kernels (`--ptx`): their `.cu.txt` is the PTX NVRTC produced, assembled with ptxas.

Usage: tools/cuda-mma-sass-audit.py <dump dir> [<dump dir> ...] [--filter gemm_] [--ptx] [--arch sm_120f] [--verbose] [--keep <dir>] [-j N]
Prints the kernels with `cond+st` > 0 (all with --verbose) and one summary row per kernel file.
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

MMA = re.compile(r"^(HMMA|IMMA|QMMA|OMMA|DMMA|BMMA|MMA|HGMMA|UTCHMMA|UTCQMMA|UTCOMMA|UTCIMMA)\b")
LINE = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")


def nvcc_path():
    for c in (os.environ.get("NVCC"), "/usr/local/cuda/bin/nvcc", "nvcc"):
        if c and (os.path.sep not in c or os.path.exists(c)):
            return c
    return "nvcc"


def tool(name):
    return os.path.join(os.path.dirname(nvcc_path()), name) if os.path.sep in nvcc_path() else name


def build(src, arch, out_dir):
    base = os.path.basename(src)
    cubin = os.path.join(out_dir, base.split(".cu")[0] + ".cubin")
    if src.endswith(".cu.txt"):
        # Slang kernels: the dump's .cu.txt is the PTX NVRTC produced; ptxas only knows the plain target.
        cmd = [tool("ptxas"), f"-arch={arch.rstrip('fa')}", "-o", cubin, src]
    else:
        cmd = [nvcc_path(), "-O3", "-std=c++17", "-cubin", f"-gencode=arch=compute_{arch[3:]},code={arch}", "-o", cubin, src]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        lines = [l for l in r.stderr.strip().splitlines() if "error" in l] or r.stderr.strip().splitlines() or ["build failed"]
        return None, lines[0][:200]
    return cubin, None


def family(path):
    # <file>_<entry>_<12-hex key>.cu -> <file>
    name = os.path.basename(path).split(".cu")[0]
    name = re.sub(r"_[0-9a-f]{12}$", "", name)
    half = len(name) // 2
    return name[:half] if name[half + 1:] == name[:half] else name


def sass(cubin):
    text = subprocess.run([tool("cuobjdump"), "-sass", cubin], capture_output=True, text=True, check=True).stdout
    funcs, name = {}, None
    for line in text.splitlines():
        m = FUNC.match(line)
        if m:
            name = m.group(1)
            funcs[name] = []
            continue
        m = LINE.match(line)
        if m and name:
            pred = (m.group(2) or "").strip()
            funcs[name].append((int(m.group(1), 16), pred, m.group(3), m.group(4)))
    return funcs


def per_lane(pred):
    # Uniform predicates (UP0..) and the true predicate split no warp.
    return pred and "UP" not in pred and "PT" not in pred


def voted(code, i, pred):
    # A predicate last written by VOTE.ALL / VOTE.ANY (a subgroup all / any) is the same on every lane.
    reg = pred.lstrip("@!")
    for _, _, op, args in reversed(code[:i]):
        dest = args.split(",")[0].strip()
        if dest == reg or (op.startswith(("ISETP", "FSETP", "PLOP3", "LOP3", "DSETP", "HSETP", "R2P", "VOTE")) and reg in args.split(",")[:2]):
            return op.startswith("VOTE")
    return False


def analyze(code):
    # Forward branches on a per-lane predicate (BRA, not BRA.U / uniform predicates): the instructions between the branch and its target
    # run on the lanes that did not take it. Regions holding a backward branch (a loop: the persistent tile loop, a barrier-wait retry,
    # a K loop guard) are kept for `cond` only; the #1274 shape is a straight-line store region with an MMA copy in it.
    regions = []
    backward = [a for a, _, op, args in code if op.startswith("BRA") and re.search(r"0x([0-9a-f]+)", args)
                and int(re.search(r"0x([0-9a-f]+)", args).group(1), 16) <= a]
    for i, (addr, pred, op, args) in enumerate(code):
        target = re.search(r"0x([0-9a-f]+)", args)
        if op.startswith("BSSY") and target:
            regions.append((addr, int(target.group(1), 16), "BSSY", False))
        elif op == "BRA" and per_lane(pred) and target and not voted(code, i, pred):
            t = int(target.group(1), 16)
            if t > addr:
                regions.append((addr, t, f"{pred} BRA", not any(addr < b < t for b in backward)))
    stores = [a for a, _, op, _ in code if op.startswith("STG") or op.startswith("RED") or op.startswith("ATOMG")]
    res = {"mma": 0, "warpsync": 0, "pred": 0, "cond": 0, "cond+st": 0, "where": []}
    for addr, pred, op, args in code:
        if op.startswith("WARPSYNC"):
            res["warpsync"] += 1
        if not MMA.match(op):
            continue
        res["mma"] += 1
        if pred:
            res["pred"] += 1
        inside = [r for r in regions if r[0] < addr < r[1]]
        if inside:
            res["cond"] += 1
            hits = [r for r in inside if r[3] and any(r[0] < s < r[1] for s in stores)]
            if hits:
                res["cond+st"] += 1
                res["where"].append(f"{addr:#06x} {pred} {op} in {', '.join(f'{r[2]} {r[0]:#06x}..{r[1]:#06x}' for r in hits)}")
    return res


def is_ptx(path):
    with open(path, errors="replace") as f:
        return any(line.startswith(".version") for _, line in zip(range(40), f))


def run(f, arch, out):
    cubin, err = build(f, arch, out)
    if not cubin:
        return f, None, err
    return f, {name: analyze(code) for name, code in sass(cubin).items()}, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--filter", default="", help="only dumps whose name contains this")
    ap.add_argument("--arch", default="sm_120f")
    ap.add_argument("--ptx", action="store_true", help="also assemble the PTX of Slang kernels (.cu.txt without a .cu)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--keep", help="directory for the cubins (default: a temporary one)")
    ap.add_argument("-j", type=int, default=min(16, os.cpu_count() or 1))
    a = ap.parse_args()

    files, seen = [], set()
    for d in a.dirs:
        for f in sorted(os.listdir(d)):
            path = os.path.join(d, f)
            if a.filter not in f:
                continue
            if not (f.endswith(".cu") or (a.ptx and f.endswith(".cu.txt") and not os.path.exists(path[:-4]) and is_ptx(path))):
                continue
            h = hashlib.sha1(open(path, "rb").read()).hexdigest()
            if h not in seen:
                seen.add(h)
                files.append(path)

    out = a.keep or tempfile.mkdtemp(prefix="mma-audit-")
    os.makedirs(out, exist_ok=True)
    bad, failed, summary = 0, 0, {}
    print(f"{'kernel':72} {'mma':>5} {'wsync':>5} {'pred':>5} {'cond':>5} {'cond+st':>7}")
    with ThreadPoolExecutor(a.j) as pool:
        results = list(pool.map(lambda f: run(f, a.arch, out), files))
    for f, funcs, err in results:
        label = os.path.basename(f).split(".cu")[0]
        if funcs is None:
            failed += 1
            print(f"{label:72} build failed: {err}")
            continue
        fam = summary.setdefault(family(f), {"sources": 0, "mma": set(), "warpsync": 0, "cond": 0, "cond+st": 0, "bad": 0})
        fam["sources"] += 1
        for r in funcs.values():
            if r["mma"] == 0:
                continue
            fam["mma"].add(r["mma"])
            fam["warpsync"] = max(fam["warpsync"], r["warpsync"])
            fam["cond"] = max(fam["cond"], r["cond"])
            fam["cond+st"] += r["cond+st"]
            if a.verbose or r["cond+st"]:
                print(f"{label:72} {r['mma']:5} {r['warpsync']:5} {r['pred']:5} {r['cond']:5} {r['cond+st']:7}")
            if r["cond+st"]:
                bad += 1
                fam["bad"] += 1
                for w in r["where"][: (None if a.verbose else 4)]:
                    print(f"    {w}")
    print()
    print(f"{'kernel file':32} {'sources':>7} {'MMA counts':40} {'max wsync':>9} {'max cond':>8} {'affected':>8}")
    for name in sorted(summary):
        fam = summary[name]
        counts = ", ".join(str(c) for c in sorted(fam["mma"])) or "-"
        print(f"{name:32} {fam['sources']:7} {counts[:40]:40} {fam['warpsync']:9} {fam['cond']:8} {fam['bad']:8}")
    print(f"{len(files)} kernel sources ({failed} failed to build), {bad} kernels with MMAs in a branch region that also stores")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
