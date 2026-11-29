#!/usr/bin/env bash
# Prefill of the integer GEMM tile on neondot against its alternatives by row count (#307), one ::notice per run.
#
# usage: int_gemm_sweep.sh Sharplight.Cli.dll MODEL.gguf "TITLE SUFFIX"
#
# Rows = prompt tokens of `--cpu --bench N` (every projection of a prompt pass has N activation rows):
#   128:   sdot 4x8 tile (default) | 4x4 tile (SHARPLIGHT_CPU_INT_GEMM_VECTORS=1) | f32 GEMM (SHARPLIGHT_CPU_INT_GEMM=0)
#   16/32: tile (default) | int-dot matvec (SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=33)
#   8:     tile (default on neondot since #343: IntGemmMinRows = 8) | int-dot matvec (SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=33)
#   5/6:   int-dot matvec (default) | tile (SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=5), whether 8 should go lower still (#343)
# One ::notice with a line per run (GitHub keeps at most 10 notices per step) carries the prefill medians of 5 (tok/s); read it with
# `python3 bench/arm64/read_ci_results.py`.
set -u
cli=$1
model=$2
suffix=$3
echo   # a ::notice must start a line

run() {  # rows label env...
  local rows=$1 label=$2
  shift 2
  local line
  line=$(env SHARPLIGHT_CPU_ISA=neondot "$@" dotnet "$cli" "$model" --cpu --bench "$rows" 2>&1 | grep -o 'prefill median of 5: [^|]*tok/s' | head -1)
  echo "rows=$rows $label: ${line:-no bench line}"
  notes="${notes:+$notes%0A}rows=$rows $label: ${line:-no bench line}"
}

notes=

run 128 "tile 4x8" SHARPLIGHT_CPU_INT_GEMM=1
run 128 "tile 4x4" SHARPLIGHT_CPU_INT_GEMM_VECTORS=1
run 128 "f32 GEMM" SHARPLIGHT_CPU_INT_GEMM=0
# Again, alternating (#343: the M1 VM had 4x4 ahead, 440 vs 369, the N2 4x8, 427 vs 367): does the order hold on a noisy host?
run 128 "tile 4x8 (2nd)" SHARPLIGHT_CPU_INT_GEMM=1
run 128 "tile 4x4 (2nd)" SHARPLIGHT_CPU_INT_GEMM_VECTORS=1
for rows in 32 16; do
  run $rows "tile 4x8" SHARPLIGHT_CPU_INT_GEMM=1
  run $rows "int-dot" SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=33
done
run 8 "tile 4x8" SHARPLIGHT_CPU_INT_GEMM=1
run 8 "int-dot" SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=33
for rows in 6 5; do
  run $rows "int-dot" SHARPLIGHT_CPU_INT_GEMM=1
  run $rows "tile 4x8" SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=5
done
echo "::notice title=int-gemm-sweep $suffix::$notes"
exit 0
