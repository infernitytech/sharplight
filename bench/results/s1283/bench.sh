#!/bin/bash
# One BenchTests.MatMulPrefill run on CUDA (per-kernel profile lines and BENCH totals; the to_f16 lines are the benchmark's x conversion).
cd "$(dirname "$0")/../../.."
[ -x ~/.dotnetup/dotnetup ] && eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
: "${SHARPLIGHT_SCRATCH:=$HOME/scratch/sharplight}"
export SHARPLIGHT_SCRATCH SHARPLIGHT_TEST_PROVIDER=cuda SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=${TYPES:-f16,bf16} SHARPLIGHT_BENCH_REPORT=1 SHARPLIGHT_BENCH_SHAPES="${SHAPES:-5120,96;1024,32;5120,64}" SHARPLIGHT_BENCH_ROWS=${ROWS:-2048}
dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method Sharplight.Vulkan.Tests.BenchTests.MatMulPrefill 2>&1 | grep -E "BENCH|matmul|splitk|reduce|convert|cast|Failed|Passed|Total"
