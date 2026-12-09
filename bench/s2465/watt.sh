#!/bin/bash
# #2465: one decode measurement of Sharplight on Metal with the GPU power log beside it: tok/s, GPU ms per step, watts, states, joule per token.
# usage: bench/s2465/watt.sh <model> <label> <depth> [NAME=VALUE ...]     (NAME=VALUE: SHARPLIGHT_* switches of this run)
# env: OUT (default $SHARPLIGHT_SCRATCH/s2465), STEPS (decode steps per run, default 256), RUNS (3), BATCH (2048), QUIET (#2479: wait, up to
#   10 minutes, until the CPUs are at least this many percent idle before the run — other slots' builds and tests share the memory bus
#   and cost a decode run up to 10 % of its tok/s; unset: start at once)
# Writes <OUT>/<label>_<depth>.{out,err,pw} and prints bench/s2445/steps.py's summary lines with J per token (watts x GPU ms per step).
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2465}; mkdir -p "$OUT"
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$ROOT/bench/s2435/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1
M=$1; L=$2; N=$3; shift 3
f=$OUT/${L}_$N
BENCH=$N; [ "$N" = 0 ] && BENCH=1
if [ -n "${QUIET:-}" ]; then
  for _ in $(seq 60); do
    IDLE=$(top -l 2 -n 0 -s 5 | awk '/CPU usage/ { v = $7 } END { sub("%", "", v); print int(v) }')
    [ "${IDLE:-0}" -ge "$QUIET" ] && break
    sleep 5
  done
fi
"$OUT/gpu_power" 100 --states > "$f.pw" & PW=$!
env SHARPLIGHT_MTL_PREFAULT_LOCK=0 SHARPLIGHT_MTL_NO_COPY=0 SHARPLIGHT_MTL_CB_LOG=1 SHARPLIGHT_BENCH_PREFILL_REPEATS=0 \
  SHARPLIGHT_BENCH_DECODE_RUNS=${RUNS:-3} SHARPLIGHT_BENCH_STEPS=${STEPS:-256} "$@" \
  python3 "$ROOT/tools/gpu_lock.py" -- "$CLI" "$M" --provider metal --bench "$BENCH" --ctx $((N + ${STEPS:-256} + 128)) --batch ${BATCH:-2048} > "$f.out" 2> "$f.err"
kill $PW
python3 "$ROOT/bench/s2445/steps.py" "$f.err" "$f.pw" --summary | sed "s/^/$L $N /"
