#!/bin/bash
# usage: sweep2.sh <out> <shapes> <rows...>; arms: label=ENV pairs in ARMS (space separated, ENV with commas)
cd ~/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/tests/Sharplight.Vulkan.Tests/bin/Release/net11.0
out=$1; shapes=$2; shift 2
for r in "$@"; do
 for arm in ${ARMS:-old=SHARPLIGHT_STREAM_K_FEWER=0 new=X=1 cm2=SHARPLIGHT_LIBRARY_GEMM_MIN_ROWS=100000}; do
  label=${arm%%=*}; e=$(echo ${arm#*=} | tr ',' ' ')
  env $e SHARPLIGHT_TEST_PROVIDER=cuda SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=${TYPES:-f16} SHARPLIGHT_BENCH_ROWS=$r SHARPLIGHT_BENCH_ITERS=${ITERS:-100} SHARPLIGHT_BENCH_SHAPES="$shapes" \
   dotnet Sharplight.Vulkan.Tests.dll -method '*BenchTests.MatMulPrefill' -showLiveOutput 2>&1 | grep -o "BENCH matmul.*" | sed "s/^/$label /" >> $out
 done
done
