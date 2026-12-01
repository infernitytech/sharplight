#!/bin/bash
# Benchmarks §275 (#599): whole-model decode steps at 2-16 rows, native gemm_kq at 5-8 rows (default) against the skinny GEMM
# (SHARPLIGHT_NATIVE_KQ_MIN_ROWS=9) and the int-dot matvec (SHARPLIGHT_CUDA_KQ_SKINNY=0), interleaved per round.
# 68a2a82ba96a, RTX PRO 4500 Blackwell (CUDA). usage: rows.sh <model.gguf> <out.txt> [rounds] [sizes]
set -u
M=$1; OUT=$2; R=${3:-2}; SIZES=${4:-2,4,5,6,7,8,9,12,16}
cd "$(dirname "$0")/../../.."
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
PB=bench/PipelineBench/bin/Release/net11.0/PipelineBench.dll
: > "$OUT"
for r in $(seq 1 "$R"); do
  for T in "" "--toggle SHARPLIGHT_NATIVE_KQ_MIN_ROWS=9" "--toggle SHARPLIGHT_CUDA_KQ_SKINNY=0"; do
    echo "== round $r $T" >> "$OUT"
    dotnet $PB "$M" --provider cuda --gen 128 --reps 50 --prefill 128 --chunks 128 --tokens 8 --slots 16 --sizes "$SIZES" --groups 1 $T 2>&1 \
      | grep "decode G=" >> "$OUT"
  done
done
