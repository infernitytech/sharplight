#!/bin/bash
# usage: mb.sh <tag> [extra env...]: BenchTests.MatMulPrefill on CUDA, TYPES (q5_k) weights, default shapes, ROWS (512) rows, 4 weight copies
T=$1; shift
cd "$(dirname "$0")/../../.."
env "$@" SHARPLIGHT_TEST_PROVIDER=cuda SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=${TYPES:-q5_k} SHARPLIGHT_BENCH_REPORT=1 SHARPLIGHT_BENCH_COPIES=${COPIES:-4} SHARPLIGHT_BENCH_ROWS=${ROWS:-512} \
  dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.MatMulPrefill" -showLiveOutput 2>&1 | grep -E "BENCH|Skipped|Failed" | grep -v "^\[" > bench/results/s357/mb_${T}_rows${ROWS:-512}.txt
