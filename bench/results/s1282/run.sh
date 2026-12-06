#!/bin/bash
# usage: run.sh <cuda|vulkan> <label> — #1282's OneFormer DiNAT-L semantic graph timing on fedora-ws (RTX 4090), with #1281's harness:
# copy bench/results/s1281/DinatTimingTests.cs into tests/Sharplight.Vision.Tests, build the suite (Release), then run this.
# Kernel kinds of the 2-run profile: python3 bench/results/s1281/kinds.py "$out/raw-<provider>-<label>.txt".
cd "$(git rev-parse --show-toplevel)"
out=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1282}
mkdir -p "$out"
SHARPLIGHT_BENCH_1281=1 SHARPLIGHT_BENCH_1281_PROFILE=1 SHARPLIGHT_BENCH_1281_RUNS=8 SHARPLIGHT_TEST_PROVIDER=$1 SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0} \
  dotnet run --project tests/Sharplight.Vision.Tests -c Release --no-build -- -method "*DinatTimingTests*" -showLiveOutput > "$out/raw-$1-$2.txt" 2>&1
grep -E "\[1281\]|Total|FAIL" "$out/raw-$1-$2.txt" | grep -v "profile (2 runs)"
