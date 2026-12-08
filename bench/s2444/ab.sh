#!/bin/bash
# #2444: per-kernel Metal profiles of kernel variants, alternated in the same minutes (profile mode keeps the GPU in its top power
# state, docs/benchmarks/2435.md; a busy machine still moves kernel times, so only compare columns of one call).
# usage: bench/s2444/ab.sh <model> <label> <rows> <rounds> <variant>...
#   variant = <name>@<VAR=value ...> (environment of that run, e.g. 'g4@SHARPLIGHT_GEMM_SG_MACROS=SG_TM2_G=4'; 'base@' = no change;
#   VARIANT_CLI=<path> runs another build's CLI, for variants that are source changes)
# env: OUT ($SHARPLIGHT_SCRATCH/s2444), SHARPLIGHT_CLI, BATCH (2048: rows per pass), PHASE (prefill)
# Prints bench/s2444/kernels.py's table (GPU ms per launch class, one column per run, rounds side by side).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2444}; mkdir -p "$OUT"
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
export SHARPLIGHT_MTL_PREFAULT_LOCK=${SHARPLIGHT_MTL_PREFAULT_LOCK:-0} SHARPLIGHT_MTL_NO_COPY=${SHARPLIGHT_MTL_NO_COPY:-0}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
M=$1; L=$2; N=$3; ROUNDS=$4; shift 4
cols=()
for r in $(seq "$ROUNDS"); do
  for v in "$@"; do
    name=${v%%@*}; vars=${v#*@}; f=$OUT/prof_${L}_${N}_${name}_$r.txt; cli=$CLI
    for kv in $vars; do case $kv in VARIANT_CLI=*) cli=${kv#VARIANT_CLI=} ;; esac; done
    # shellcheck disable=SC2086
    env $vars SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=400 SHARPLIGHT_BENCH_PREFILL_REPEATS=1 SHARPLIGHT_BENCH_DECODE_RUNS=1 SHARPLIGHT_BENCH_STEPS=${STEPS:-8} \
      python3 "$ROOT/tools/gpu_lock.py" -- "$cli" "$M" --provider metal --bench "$N" --ctx $((N + 128)) --batch "${BATCH:-2048}" > "$f" 2>&1
    grep -c "fallback" "$f" > /dev/null && grep -m 3 "fallback" "$f" >&2
    cols+=("$name.$r=$f")
  done
done
python3 "$HERE/kernels.py" --phase "${PHASE:-prefill}" "${cols[@]}"
