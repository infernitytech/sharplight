#!/bin/bash
# #598: bench/results/s505/ab.sh for a shared host. Before each process it waits until the host is quiet (fewer than QUIET busy CPUs
# over 3 s) and records the busy CPUs outside the pinned set during the process ("busyOut") in each JSON line.
# Variants: "new" (this build), "off" (SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE=1), "base" (BASE, optional OnnxBench.dll, run without
# the toggle, e.g. a build with CpuArenaPacker.MaxGrowthDivisor = 1, i.e. no cap).
# usage: ab.sh <out.jsonl> <rounds> <runs> <manifest...>   env: CONFIGS ("cpus:threads ..."), BASE, NEW, QUIET (default 3)
OUT=$1; ROUNDS=$2; RUNS=$3; shift 3
H=$(cd "$(dirname "$0")" && pwd)
NEW=${NEW:-$H/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
SNAP=$(mktemp)
for m in "$@"; do for c in ${CONFIGS:-0-6:7 0-13:14 0-47:48}; do for r in $(seq "$ROUNDS"); do
  vs="off new ${BASE:+base}"; [ $((r % 2)) = 0 ] && vs="${BASE:+base} new off"
  for v in $vs; do
    d=$NEW; [ $v = base ] && d=$BASE
    off=; [ $v = off ] && off=1
    while :; do
      python3 "$H/busy.py" snap > "$SNAP"; sleep 3
      b=$(python3 "$H/busy.py" diff "$SNAP" -)
      python3 -c "import sys; sys.exit(0 if $b < ${QUIET:-3} else 1)" && break
    done
    python3 "$H/busy.py" snap > "$SNAP"
    res=$(SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE=$off SHARPLIGHT_CPU_THREADS=${c#*:} taskset -c ${c%:*} dotnet "$d" "$SHARPLIGHT_ONNX_MODELS/ref/$m" cpu --runs "$RUNS" --batch 1 2>&1)
    b=$(python3 "$H/busy.py" diff "$SNAP" "${c%:*}")
    echo "$res" | python3 -c '
import sys, json
r = json.loads([l[7:] for l in sys.stdin if l.startswith("RESULT ")][-1])
print(json.dumps(dict(variant=sys.argv[1], config=sys.argv[2], model=r["model"], minMs=r["minMs"], medMs=r["medMs"], parity=r["parityOk"], busyOut=float(sys.argv[3]))))' $v $c $b >> "$OUT"
  done
done; done; done
rm -f "$SNAP"
