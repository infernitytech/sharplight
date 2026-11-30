import json, sys, collections
rows = collections.defaultdict(list)
for l in open(sys.argv[1]):
    d = json.loads(l); r = d["result"]
    if r is None: continue
    rows[(r["model"], r["batch"], d["precision"], d["build"])].append((r["gpuMinMs"], r["minMs"], r["parityOk"]))
keys = sorted({k[:3] for k in rows})
print("| model | batch | precision | main GPU / wall min | #425 GPU / wall min | GPU |")
print("|---|---:|---|---:|---:|---:|")
for k in keys:
    m = rows[k + ("main",)]; b = rows[k + ("branch",)]
    mg = min(x[0] for x in m); mw = min(x[1] for x in m); bg = min(x[0] for x in b); bw = min(x[1] for x in b)
    ok = all(x[2] for x in b) if k[2] == "strict" else True
    print(f"| {k[0]} | {k[1]} | {k[2]} | {mg:.2f} / {mw:.2f} | {bg:.2f} / {bw:.2f}{'' if ok else ' (parity!)'} | {100*(bg/mg-1):+.1f} % |")
