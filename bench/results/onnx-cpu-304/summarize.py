"""Per tag / model / batch / engine: min of the rounds' minMs and medMs, worst RMS (ab.jsonl of ab.sh)."""
import json, sys, collections
d = collections.defaultdict(list)
for l in open(sys.argv[1] if len(sys.argv) > 1 else "ab.jsonl"):
    j = json.loads(l)
    d[(j["tag"], j["manifest"].split("/")[-1].replace(".json", ""), j["batch"])].append(j)
print("| tier | model | batch | sl min / med ms | sl@main min / med ms | ort-cpu min / med ms | new / main |")
print("|---|---|---|---|---|---|---|")
for (tag, m, b), rows in d.items():
    e = {}
    for eng in ("sl", "sl@main", "ort-cpu"):
        r = [x for x in rows if x["engine"] == eng]
        e[eng] = (min(x["minMs"] for x in r), min(x["medMs"] for x in r)) if r else (float("nan"),) * 2
    print(f"| {tag} | {m} | {b} | " + " | ".join(f"{e[k][0]:.1f} / {e[k][1]:.1f}" for k in e) + f" | {e['sl'][0] / e['sl@main'][0]:.3f} |")
