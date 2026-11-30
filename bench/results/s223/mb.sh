#!/bin/bash
# s198/mb.sh writing here: mb.sh <tag> [extra env...] -> mb_<tag>_rows<ROWS>.txt (BENCH lines), full log in logs/
T=$1; shift
cd "$(dirname "$0")/../../.."
D=bench/results/s223; mkdir -p $D/logs
env "$@" SHARPLIGHT_TEST_PROVIDER=cuda SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=${TYPES:-q4_k,q5_k} SHARPLIGHT_BENCH_REPORT=1 SHARPLIGHT_BENCH_COPIES=${COPIES:-4} SHARPLIGHT_BENCH_ROWS=${ROWS:-512} \
  dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.MatMulPrefill" -showLiveOutput > $D/logs/mb_${T}_rows$ROWS.log 2>&1
grep -E "BENCH|Skipped|Failed" $D/logs/mb_${T}_rows$ROWS.log | grep -v "^\[" > $D/mb_${T}_rows$ROWS.txt
