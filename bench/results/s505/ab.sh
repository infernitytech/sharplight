#!/bin/bash
# #505: arena layout A/B of the CPU provider: "new" (this build), "off" (SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE=1), "base" (BASE, optional OnnxBench.dll),
# interleaved with alternating order, one JSON line per process.
# usage: ab.sh <out.jsonl> <rounds> <runs> <manifest...>   env: CONFIGS ("cores:threads ..."), BASE, NEW
OUT=$1; ROUNDS=$2; RUNS=$3; shift 3
H=$(cd "$(dirname "$0")" && pwd)
NEW=${NEW:-$H/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
for m in "$@"; do for c in ${CONFIGS:-0-7:8 0-15:16}; do for r in $(seq "$ROUNDS"); do
  vs="off new ${BASE:+base}"; [ $((r % 2)) = 0 ] && vs="${BASE:+base} new off"
  for v in $vs; do
    d=$NEW; [ $v = base ] && d=$BASE
    off=; [ $v = off ] && off=1
    SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE=$off SHARPLIGHT_CPU_THREADS=${c#*:} taskset -c ${c%:*} dotnet "$d" "$SHARPLIGHT_ONNX_MODELS/ref/$m" cpu --runs "$RUNS" --batch 1 2>&1 |
      python3 -c '
import sys, json
r = json.loads([l[7:] for l in sys.stdin if l.startswith("RESULT ")][-1])
print(json.dumps(dict(variant=sys.argv[1], config=sys.argv[2], model=r["model"], minMs=r["minMs"], medMs=r["medMs"], parity=r["parityOk"])))' $v $c >> "$OUT"
  done
done; done; done
