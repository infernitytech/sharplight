#!/bin/bash
# usage: mb.sh <provider> <types> <shapes> [extra env...]
P=$1; T=$2; S=$3; shift 3
cd "$(dirname "$0")/../../.."
env "$@" SHARPLIGHT_TEST_PROVIDER=$P SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=$T SHARPLIGHT_BENCH_SHAPES="$S" SHARPLIGHT_BENCH_REPORT=1 SHARPLIGHT_BENCH_COPIES=${COPIES:-4} SHARPLIGHT_BENCH_ROWS=${ROWS:-512} SHARPLIGHT_VK_DEVICES=0 \
  dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.MatMulPrefill" -showLiveOutput 2>&1 | grep -E "BENCH|gemm_cm2|Skipped|Failed" | grep -v "^\[" 
