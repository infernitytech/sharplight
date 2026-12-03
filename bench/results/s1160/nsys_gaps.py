import csv, collections
for T in ("16", "128"):
    rows = list(csv.DictReader(open(f"tr_{T}_cuda_gpu_trace.csv")))
    ks = sorted((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"], r["GrdX"], r["GrdY"], r["DymSMem (MB)"]) for r in rows if not r["Name"].startswith("["))
    samples = [i for i, k in enumerate(ks) if k[2] == "sample"]
    steps = list(zip(samples[-9:-1], samples[-8:]))
    spans, busys, before, after, dur, gm_all = [], [], [], [], [], []
    for a, b in steps:
        seg = ks[a + 1:b + 1]
        spans.append(seg[-1][0] + seg[-1][1] - seg[0][0]); busys.append(sum(k[1] for k in seg))
        for j, k in enumerate(seg):
            if k[2] == "gemm_fp4_native" and int(k[3] or 0) * int(k[4] or 1) > 600:
                dur.append(k[1]); before.append(k[0] - (seg[j-1][0] + seg[j-1][1])); after.append(seg[j+1][0] - (k[0] + k[1])); gm_all.append(k)
    n = len(steps)
    print(f"tile {T}: {n} steps; span {sum(spans)/n/1e6:.3f} ms, kernel sum {sum(busys)/n/1e6:.3f} ms, idle {(sum(spans)-sum(busys))/n/1e6:.3f} ms; "
          f"grouped GEMMs {len(dur)//n}/step avg {sum(dur)/len(dur)/1e3:.1f} us (sum {sum(dur)/n/1e6:.3f} ms), gap before {sum(before)/len(before)/1e3:.2f} us, after {sum(after)/len(after)/1e3:.2f} us; grid {gm_all[0][3]}x{gm_all[0][4]}")
