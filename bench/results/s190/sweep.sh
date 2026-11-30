#!/bin/bash
# usage: sweep.sh <provider> <rounds> <types> [extra env...]: base vs GEMM_FETCH_ALWAYS=1, gemm_cm2 minimum µs per launch
# (T = 512, 4 weight copies) for the shapes of §139. Prints "round variant type shape us".
P=$1; R=$2; TYPES=$3; shift 3
S="5120,17408;17408,5120;5120,6144;4096,14336;14336,4096;4096,4096"
cd "$(dirname "$0")/../../.."
for r in $(seq 1 $R); do
  for t in $TYPES; do
    for v in base FA; do
      M=""; [ $v = FA ] && M="SHARPLIGHT_GEMM_MACROS=GEMM_FETCH_ALWAYS=1"
      env "$@" $M SHARPLIGHT_TEST_PROVIDER=$P SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=$t SHARPLIGHT_BENCH_SHAPES="$S" SHARPLIGHT_BENCH_REPORT=1 \
        SHARPLIGHT_BENCH_COPIES=${COPIES:-4} SHARPLIGHT_BENCH_ROWS=${ROWS:-512} SHARPLIGHT_VK_DEVICES=0 \
        dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.MatMulPrefill" -showLiveOutput 2>&1 \
        | grep -E "min .* gemm_cm2 " | grep -v "→.*+" | sed -E "s/.*min +([0-9.]+) us +matmul \[([0-9]+)→([0-9]+)\].*/r$r $v $t \2→\3 \1/"
    done
  done
done
