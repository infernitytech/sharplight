#!/bin/zsh
# usage: bench.sh  (runs all cells, 3 processes each)
cd "$(git rev-parse --show-toplevel)"
run() { # label channels taps layers rows iters
  for i in 1 2 3; do
    SHARPLIGHT_BENCH=1 SHARPLIGHT_TEST_PROVIDER=metal SHARPLIGHT_BENCH_CHANNELS=$2 SHARPLIGHT_BENCH_TAPS=$3 SHARPLIGHT_BENCH_ACT=none SHARPLIGHT_BENCH_LAYERS=$4 SHARPLIGHT_BENCH_ROWS=$5 SHARPLIGHT_BENCH_ITERS=$6 \
      python3 tools/gpu_lock.py -- dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.ConvDecodeState" 2>&1 | grep -E "BENCH|FAIL|rror" | sed "s/^/$1 run$i: /"
  done
}
run hcm7b 4096 128 9 64 200
run hcm7b 4096 128 9 16 300
run hcm7b 4096 128 9 1 500
run hcm1b 1920 128 7 64 300
run hcm1b 1920 128 7 1 500
run hcs7b 4096 7 9 64 500
run hcs7b 4096 7 9 1 500
run short7b 12288 3 27 64 500
run short7b 12288 3 27 1 500
run pertoken 6144 4 24 64 500
run pertoken 6144 4 24 1 500
