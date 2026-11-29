#!/usr/bin/env bash
# Prefill of the integer GEMM tile on neondot against its alternatives by row count (#307), one ::notice per run.
#
# usage: int_gemm_sweep.sh Sharplight.Cli.dll MODEL.gguf "TITLE SUFFIX"
#
# Rows = prompt tokens of `--cpu --bench N` (every projection of a prompt pass has N activation rows):
#   128:   sdot 4x8 tile (default) | 4x4 tile (SHARPLIGHT_CPU_INT_GEMM_VECTORS=1) | f32 GEMM (SHARPLIGHT_CPU_INT_GEMM=0)
#   16/32: tile (default, IntGemmMinRows = 16) | int-dot matvec (SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=33)
#   8:     int-dot matvec (default) | tile (SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=6)
# The notice carries the prefill median of 5 (tok/s); read them with `python3 bench/arm64/read_ci_results.py`.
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
  echo "::notice title=int-gemm-sweep $suffix::rows=$rows $label: ${line:-no bench line}"
}

run 128 "tile 4x8" SHARPLIGHT_CPU_INT_GEMM=1
run 128 "tile 4x4" SHARPLIGHT_CPU_INT_GEMM_VECTORS=1
run 128 "f32 GEMM" SHARPLIGHT_CPU_INT_GEMM=0
for rows in 32 16; do
  run $rows "tile 4x8" SHARPLIGHT_CPU_INT_GEMM=1
  run $rows "int-dot" SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=33
done
run 8 "int-dot" SHARPLIGHT_CPU_INT_GEMM=1
run 8 "tile 4x8" SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=6
exit 0
