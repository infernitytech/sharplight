"""#1777 summary: closed-loop cells (loadgen JSON) and prompt-bearing step classes (step profiles) per variant.
usage: sum.py <dir>...   (files <variant>.closed_c<N>.json, <variant>.steps.csv.gz)"""
import csv, glob, gzip, json, os, sys, collections
for d in sys.argv[1:]:
    print(f"## {d}")
    print("| variant | streams | tok/s | ITL p50 | p95 | p99 | TTFT p50 |")
    print("|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(f"{d}/*.closed_c*.json")):
        j = json.load(open(f)); v = os.path.basename(f).split(".")[0]
        print(f"| {v} | {j['concurrency']} | {j['agg_tok_s']:.1f} | {j['itl_p50_ms']:.1f} | {j['itl_p95_ms']:.1f} | {j['itl_p99_ms']:.1f} | {j['ttft_p50_ms']:.0f} |")
    for f in sorted(glob.glob(f"{d}/*.steps.csv.gz")):
        rows = list(csv.DictReader(gzip.open(f, "rt")))
        c = collections.defaultdict(lambda: [0, 0.0, 0])
        for r in rows:
            dec, p = int(r["decode_rows"]), int(r["prompt_rows"]) + int(r["pad_rows"] or 0)
            if p == 0 or dec == 0:
                continue
            t = dec + p
            k = "<=64" if t <= 64 else "65-127" if t < 128 else "128k" if t % 128 == 0 else "128k+1..+64" if t % 128 <= 64 else "128k+65..+127"
            ms = float(r["gpu_ms"] or r["run_ms"] or 0)
            c[k][0] += 1; c[k][1] += ms; c[k][2] += p
        print(f"{os.path.basename(f)}: " + "; ".join(f"{k} n={v[0]} {v[1]/v[0]:.0f} ms {v[1]/max(1,v[2]):.2f} ms/prompt row" for k, v in sorted(c.items())))
