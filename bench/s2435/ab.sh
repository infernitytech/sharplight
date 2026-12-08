#!/bin/bash
# #2435: Sharplight against mlx-lm on one MLX checkpoint with the same run on both sides and a recorded GPU power state.
# Each engine run is one process: 1 untimed + REPS (3) timed prefills of N random tokens from an empty cache, back to back, nothing
# between them (Sharplight: --bench N with SHARPLIGHT_BENCH_PREFILL_REPEATS; mlx-lm: bench/s2236/mlx_bench.py --pp N without tg points).
# The order alternates per round (odd rounds Sharplight first). COOL seconds of idle GPU precede every engine run (0: back to back,
# the state of the bench/s2236 matrix; ~120: from an idle machine). gpu_power samples the GPU's watts and performance states beside
# every run, mem_guard.py records memory, SHARPLIGHT_MTL_CB_LOG=1 the command buffer times of Sharplight's passes.
#
# usage: bench/s2435/ab.sh <mlx model dir> <label> [rounds = 3]
# env: N (16384), REPS (3), COOL (0), BATCH (2048), OUT ($SHARPLIGHT_SCRATCH/s2435), MLX_VENV (~/.venvs/vllm-metal), SHARPLIGHT_CLI
# Prints one line per engine run: label, round, engine, the timed prefills' tok/s (mean of REPS, the matrix's statistic, and each
# run), mean GPU watts and mean performance state index over the process's busy samples.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2435}; mkdir -p "$OUT"
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
MLX_VENV=${MLX_VENV:-$HOME/.venvs/vllm-metal}
N=${N:-16384}; REPS=${REPS:-3}; COOL=${COOL:-0}; BATCH=${BATCH:-2048}
export SHARPLIGHT_MTL_PREFAULT_LOCK=${SHARPLIGHT_MTL_PREFAULT_LOCK:-0} SHARPLIGHT_MTL_NO_COPY=${SHARPLIGHT_MTL_NO_COPY:-0}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
M=$1; L=$2; ROUNDS=${3:-3}
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$HERE/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1

run() {  # run <engine> <round>
  local eng=$1 r=$2 f=$OUT/${L}_${1}_$2 rates
  [ "$COOL" = 0 ] || sleep "$COOL"
  "$OUT/gpu_power" 500 --states > "$f.pw" & local pw=$!
  if [ "$eng" = sharplight ]; then
    SHARPLIGHT_MTL_CB_LOG=1 SHARPLIGHT_BENCH_STEPS=1 SHARPLIGHT_BENCH_PREFILL_REPEATS=$((REPS - 1)) SHARPLIGHT_BENCH_DECODE_RUNS=1 \
      python3 "$ROOT/tools/gpu_lock.py" -- python3 "$ROOT/bench/s2236/mem_guard.py" "$L $eng $r" "$OUT/mem.tsv" -- \
      "$CLI" "$M" --provider metal --bench "$N" --ctx $((N + 128)) --batch "$BATCH" > "$f.out" 2> "$f.err"
    rates=$(python3 "$HERE/cb_passes.py" "$f.err" --rates "$N" "$REPS")
  else
    python3 "$ROOT/tools/gpu_lock.py" -- python3 "$ROOT/bench/s2236/mem_guard.py" "$L $eng $r" "$OUT/mem.tsv" -- \
      "$MLX_VENV/bin/python" -I "$ROOT/bench/s2236/mlx_bench.py" "$M" "$L" --pp "$N" --tg "" --reps "$REPS" --batch "$BATCH" > "$f.out" 2> "$f.err"
    rates=$(python3 - "$f.out" <<'PY'
import json, sys
for l in open(sys.argv[1]):
    if l.startswith('{"pp'):
        v = next(iter(json.loads(l).values()))
        print(f"{v['tok_s_mean']:.1f} ({' '.join(f'{x:.0f}' for x in v['runs'])})")
PY
)
  fi
  kill $pw 2> /dev/null; wait $pw 2> /dev/null
  echo "$L round $r $eng: ${rates:-fail} tok/s | $(python3 "$HERE/power_summary.py" "$f.pw")"
}

for r in $(seq "$ROUNDS"); do
  if [ $((r % 2)) = 1 ]; then run sharplight "$r"; run mlx "$r"; else run mlx "$r"; run sharplight "$r"; fi
done
