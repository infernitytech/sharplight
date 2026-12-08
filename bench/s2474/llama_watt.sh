#!/bin/bash
# #2474: llama.cpp's decode speed with the GPU power beside it: llama-bench -p 0 -n 512 -r 3 -ngl 99 -fa 1 with a `gpu_power 100 --states`
# log, the power as the mean of the samples taken while the GPU was >= 99 % active (the load and the pauses between repetitions excluded).
# usage: bench/s2474/llama_watt.sh <gguf>      env: LLAMA_BIN (default ~/src/llama.cpp-b12774/build/bin), OUT (default $SHARPLIGHT_SCRATCH/s2474)
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2474}; mkdir -p "$OUT"
BIN=${LLAMA_BIN:-$HOME/src/llama.cpp-b12774/build/bin}
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$ROOT/bench/s2435/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1
"$OUT/gpu_power" 100 --states > "$OUT/llama.pw" & PW=$!
python3 "$ROOT/tools/gpu_lock.py" -- "$BIN/llama-bench" -m "$1" -p 0 -n 512 -r 3 -ngl 99 -fa 1 2> "$OUT/llama.err" | tee "$OUT/llama.out"
kill $PW
python3 - "$ROOT" "$OUT/llama.pw" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/s2445")
from steps import mean_state, power
rows = [p for p in power(sys.argv[2]) if p[2] >= 99]
total = {}
for p in rows:
    for k, v in p[3].items():
        total[k] = total.get(k, 0) + v
print(f"llama.cpp power samples with the GPU >= 99 % active: {len(rows)}, mean {sum(p[1] for p in rows) / max(1, len(rows)):.1f} W, state P{mean_state(total):.1f}")
PY
