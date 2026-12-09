#!/bin/bash
# #2541: decode attention time per layer from the model's per-launch profile (SHARPLIGHT_MTL_PROFILE=1), for one form.
# usage: bench/s2541/prof.sh <model> <label> <depth> [NAME=VALUE ...]     (NAME=VALUE: SHARPLIGHT_* switches of this run)
# env: OUT (default $SHARPLIGHT_SCRATCH/s2541), STEPS (decode steps, default 16), ROWS (rows per decode step through PplBench: not here, see rows.sh)
# Prints: <label> <depth>: attention launches per step, mean over the layers of the fastest launch and of the mean launch (µs), GPU ms per step.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2541}; mkdir -p "$OUT"
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
M=$1; L=$2; N=$3; shift 3
BENCH=$N; [ "$N" = 0 ] && BENCH=1
f=$OUT/prof_${L}_$N
env SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=2000 SHARPLIGHT_BENCH_PREFILL_REPEATS=0 SHARPLIGHT_BENCH_DECODE_RUNS=1 SHARPLIGHT_BENCH_STEPS=${STEPS:-16} "$@" \
  python3 "$ROOT/tools/gpu_lock.py" -- "$CLI" "$M" --provider metal --bench "$BENCH" --ctx $((N + ${STEPS:-16} + 128)) --batch ${BATCH:-2048} > "$f.out" 2> "$f.err"
awk -v l="$L $N" '
  /^--- decode/ { dec = 1; next }
  /^--- / { dec = 0 }
  dec && /GPU time/ { gpu = $3 }
  dec && / attention / { n++; calls = $4 + 0; min += $6; mean += $1 * 1000 / calls }
  dec && / (decode_combine|attention_combine) / { nc++; cmin += $6 }
  END { if (n) printf "%s: %d layers, fastest %.2f us, mean %.2f us per layer%s, GPU %.3f ms per profiled step\n", l, n, min / n, mean / n, nc ? sprintf(" (+ combine %.2f)", cmin / nc) : "", gpu / calls; else print l ": no attention lines" }' "$f.err"
