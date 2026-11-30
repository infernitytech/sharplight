#!/bin/bash
# #318: per-shape sums of the 3x3 stride-1 convs' per-op minima (SHARPLIGHT_CPU_PROFILE=min) of one OnnxBench run, one JSON line.
# usage: perop.sh <label> <manifest> <batch> <runs>   env: DLL, CORES (taskset list, empty = unpinned), THREADS, SHARPLIGHT_* switches
DLL=${DLL:-$(cd "$(dirname "$0")/../../onnx" && pwd)/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
PIN=(); [ -n "$CORES" ] && PIN=(taskset -c "$CORES")
TH=(); [ -n "$THREADS" ] && TH=(env SHARPLIGHT_CPU_THREADS=$THREADS)
SHARPLIGHT_CPU_PROFILE=min "${TH[@]}" "${PIN[@]}" dotnet $DLL $SHARPLIGHT_ONNX_MODELS/ref/$2 cpu --runs $4 --batch $3 2>&1 | python3 -c '
import sys, json, re
label = sys.argv[1]
lines = sys.stdin.read().splitlines()
res = [json.loads(l[7:]) for l in lines if l.startswith("RESULT ")][-1]
shapes = {}
for l in lines:
    m = re.match(r"\s+(Conv\S*)\s+(\d+x\d+x\d+x\d+>\d+) k3s1 .*?(tasks \S+)?(?: \(\d+ tiles\))?\s+([\d.]+) us$", l)
    if m:
        k = m.group(2) + (" w" if m.group(1).startswith("Conv.wino") else " d")
        shapes.setdefault(k, []).append(float(m.group(4)))
print(json.dumps(dict(label=label, model=res["model"], batch=res["batch"], minMs=res.get("minMs"), medMs=res.get("medMs"),
    parity=res.get("parityOk"), conv3Ms=round(sum(sum(v) for v in shapes.values()) / 1000, 3),
    shapes={k: [round(sum(v)), len(v)] for k, v in sorted(shapes.items())})))
' "$1"
