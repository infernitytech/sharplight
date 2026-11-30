#!/usr/bin/env python3
"""Summarizes ab.jsonl (ab.sh): per case the best GPU / wall minimum of each build and whether the outputs' error stats are identical."""
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["result"]:
        by[r["case"]][r["build"]].append(r["result"])
print(f"{'case':34} {'gpu main':>9} {'gpu br':>9} {'d%':>6} {'min main':>9} {'min br':>9} {'d%':>6} outputs")
for case, b in by.items():
    m, br = b["main"], b["branch"]
    gm, gb = min(x["gpuMinMs"] for x in m), min(x["gpuMinMs"] for x in br)
    wm, wb = min(x["minMs"] for x in m), min(x["minMs"] for x in br)
    same = all(json.dumps(x["outputs"]) == json.dumps(m[0]["outputs"]) for x in m + br)
    print(f"{case:34} {gm:9.3f} {gb:9.3f} {100*(gb/gm-1):+6.1f} {wm:9.3f} {wb:9.3f} {100*(wb/wm-1):+6.1f} {'identical' if same else 'DIFFER'}")
