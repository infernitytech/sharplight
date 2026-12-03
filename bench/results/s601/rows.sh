#!/bin/bash
# Benchmarks §276.2 (#601), after s599/rows.sh: on Ada (RTX 4090) whole-model decode steps at 4-9 rows, the int-dot matvec at 5-8 rows
# (default, #446) against gemm_kq_native there (SHARPLIGHT_CUDA_KQ_SKINNY=1: the matvec stops at 4 rows, #599 gives 5-8 to the native GEMM)
# and the skinny GEMM (SHARPLIGHT_CUDA_KQ_SKINNY=1 SHARPLIGHT_NATIVE_KQ_MIN_ROWS=9), interleaved per round.
# fedora-ws, RTX 4090 (CUDA); DOTNET_DIR = the .NET 11 SDK folder. usage: rows.sh <model.gguf> <out.txt> [rounds] [sizes] [extra args]
set -u
M=$1; OUT=$2; R=${3:-2}; SIZES=${4:-4,5,6,7,8,9}; EXTRA=${5:-}
cd "$(dirname "$0")/../../.."
D=${DOTNET_DIR:-$HOME/.local/share/dotnetup/dotnet}; export PATH=$D:$PATH DOTNET_ROOT=$D
PB=bench/PipelineBench/bin/Release/net11.0/PipelineBench.dll
: > "$OUT"
for r in $(seq 1 "$R"); do
  for T in "" "--toggle SHARPLIGHT_CUDA_KQ_SKINNY=1" "--toggle SHARPLIGHT_CUDA_KQ_SKINNY=1 --toggle SHARPLIGHT_NATIVE_KQ_MIN_ROWS=9"; do
    echo "== round $r $T" >> "$OUT"
    dotnet $PB "$M" --provider cuda --gen 128 --reps 50 --prefill 128 --chunks 128 --tokens 8 --slots 16 --sizes "$SIZES" --groups 1 $EXTRA $T 2>&1 \
      | grep "decode G=" >> "$OUT"
  done
done
