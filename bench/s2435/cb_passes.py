#!/usr/bin/env python3
"""#2435: per-pass times from a SHARPLIGHT_MTL_CB_LOG=1 log (standard error of `sharplight --bench N --batch 2048`).

An execution is the command buffers that were waited for together (a prompt pass: its first 64 launches and the rest). Per execution of
at least --min-launches (300) launches: GPU time first start to last end, the GPU's idle time before it (previous end to this start),
the host's time between the previous completion and this commit, commit to GPU start, GPU end to the host's wake-up, and the wall
time from the previous completion. Prompt passes are told from decode steps by their GPU time (--min-ms, default 200).

usage: cb_passes.py <log> [--min-ms 200] [--passes 8]      table: one line per prefill (its passes' GPU ms) and the sums
       cb_passes.py <log> --rates <N> <reps>                the timed prefills' tok/s as the matrix reports them: mean (each run)"""
import sys


def executions(path):
    rows = []
    for line in open(path):
        if line.startswith("[mtl-cb]"):
            f = line.split()
            rows.append(dict(n=int(f[2]), commit=float(f[4]), wait=float(f[6]), done=float(f[8]), k0=float(f[10]), g0=float(f[13]), g1=float(f[14])))
    out, i, prev = [], 0, None
    while i < len(rows):
        group = [rows[i]]
        while i + 1 < len(rows) and rows[i + 1]["done"] == group[0]["done"]:
            i += 1
            group.append(rows[i])
        i += 1
        e = dict(launches=sum(x["n"] for x in group), buffers=len(group), gpu=group[-1]["g1"] - group[0]["g0"],
                 busy=sum(x["g1"] - x["g0"] for x in group), commit=group[0]["commit"], g0=group[0]["g0"], g1=group[-1]["g1"], done=group[-1]["done"])
        e["idle"] = e["g0"] - prev["g1"] if prev else 0.0
        e["host"] = e["commit"] - prev["done"] if prev else 0.0
        e["wall"] = e["done"] - prev["done"] if prev else e["done"] - e["commit"]
        out.append(e)
        prev = e
    return out


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    ex = executions(sys.argv[1])
    passes = [e for e in ex if e["gpu"] >= arg("--min-ms", 200.0)]
    per = arg("--passes", 8)
    if "--rates" in sys.argv:
        i = sys.argv.index("--rates")
        n, reps = int(sys.argv[i + 1]), int(sys.argv[i + 2])
        per = max(1, -(-n // 2048))
        # prefill 0 is the warm-up, 1..reps the timed ones (the decode runs' prefills follow)
        timed = [sum(e["wall"] for e in passes[k * per:(k + 1) * per]) for k in range(1, reps + 1) if len(passes) >= (k + 1) * per]
        if timed:
            rates = [n / t * 1000 for t in timed]
            print(f"{sum(rates) / len(rates):.1f} ({' '.join(f'{r:.0f}' for r in rates)})")
        return
    print("prefill  wall ms   GPU ms  idle GPU  host  commit->start  end->wake | GPU ms per pass")
    for k in range(0, len(passes) - per + 1, per):
        p = passes[k:k + per]
        inner = p[1:]   # the first pass's gaps belong to what ran before the prefill
        print(f"{k // per:7d} {sum(e['wall'] for e in p):8.0f} {sum(e['gpu'] for e in p):8.0f} {sum(e['idle'] for e in inner):9.2f} "
              f"{sum(e['host'] for e in inner):5.2f} {sum(e['g0'] - e['commit'] for e in p):14.2f} {sum(e['done'] - e['g1'] for e in p):9.2f} | "
              + " ".join(f"{e['gpu']:.0f}" for e in p))
    lost = [e["busy"] / e["gpu"] for e in passes]
    print(f"{len(passes)} passes, {passes[0]['buffers']} command buffers each; GPU busy share inside a pass {min(lost) * 100:.2f}-{max(lost) * 100:.2f} %")


if __name__ == "__main__":
    main()
