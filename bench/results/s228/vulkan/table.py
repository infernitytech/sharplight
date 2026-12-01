import json,collections,sys
R=collections.defaultdict(list); rms=collections.defaultdict(set); miss=0
for l in open(sys.argv[1]):
    d=json.loads(l); r=d["result"]
    if r is None: miss+=1; continue
    k=(r["model"],r["batch"],d["precision"]); R[k,d["arm"]].append((r["gpuMinMs"],r["minMs"],r["parityOk"]))
    rms[k,d["arm"]].add(max(float(o["Rms"]) for o in r["outputs"]))
print("missing",miss)
for (k,a),v in R.items():
    print(k,f"{a:13}",f"gpu {min(x[0] for x in v):.3f} wall {min(x[1] for x in v):.3f}","gpu all",[round(x[0],2) for x in v],all(x[2] for x in v),sorted(rms[k,a]))
