#!/usr/bin/env python3
"""#1636: compares the SASS of two cubin folders (tools/cuda-mma-sass-audit.py --keep) kernel by kernel: MMA / WARPSYNC / BRA counts
and the floating-point instruction mix (FFMA / FMUL / FADD / MUFU / F2F / ... counts), which the predicated stores must leave alone.
sass_ops.py <before cubins> <after cubins>"""
import collections, os, re, subprocess, sys

OP = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)")
FP = ("FFMA", "FMUL", "FADD", "FMNMX", "MUFU", "F2F", "F2FP", "HFMA2", "HMUL2", "HADD2", "FSETP", "FSEL", "FCHK")
MMA = ("HMMA", "IMMA", "QMMA", "OMMA")


def ops(cubin):
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", cubin], capture_output=True, text=True).stdout
    c = collections.Counter()
    for line in out.splitlines():
        m = OP.match(line)
        if m:
            c[m.group(1)] += 1
    return c


before, after = sys.argv[1:3]
rows = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0])   # files, fp-mix equal, mma b/a, warpsync b/a, bra b/a
for f in sorted(os.listdir(after)):
    if not f.endswith(".cubin") or not os.path.exists(os.path.join(before, f)):
        continue
    b, a = ops(os.path.join(before, f)), ops(os.path.join(after, f))
    k = re.sub(r"_[0-9a-f]{12}\.cubin$", "", f)
    r = rows[k]
    r[0] += 1
    r[1] += all(b[o] == a[o] for o in FP)
    r[2] += sum(b[o] for o in MMA); r[3] += sum(a[o] for o in MMA)
    r[4] += b["WARPSYNC"]; r[5] += a["WARPSYNC"]
    r[6] += b["BRA"]; r[7] += a["BRA"]
    if not all(b[o] == a[o] for o in FP):
        print("fp mix differs:", f, {o: (b[o], a[o]) for o in FP if b[o] != a[o]})
print(f"| kernel | cubins | same FP mix | MMA before / after | WARPSYNC before / after | BRA before / after |")
print("|---|---:|---:|---:|---:|---:|")
for k, r in rows.items():
    print(f"| `{k}` | {r[0]} | {r[1]} | {r[2]} / {r[3]} | {r[4]} / {r[5]} | {r[6]} / {r[7]} |")
