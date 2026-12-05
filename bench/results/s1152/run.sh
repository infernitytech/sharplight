#!/bin/bash
# usage: run.sh label  (from a checkout with DinatTimingTests.cs copied into tests/Sharplight.Vision.Tests and the suite built; CUDA provider)
cd "$(git rev-parse --show-toplevel)"
mkdir -p "${OUT:-/tmp/s1152}"
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > ${OUT:-/tmp/s1152}/mem-$1.txt &
smi=$!
SHARPLIGHT_BENCH_1152=1 SHARPLIGHT_TEST_PROVIDER=cuda dotnet run --project tests/Sharplight.Vision.Tests -c Release --no-build -- -method "*DinatTimingTests*" -showLiveOutput 2>&1 | grep -E "\[1152\]|^ +[0-9.]+ ms|Total|FAIL" > ${OUT:-/tmp/s1152}/out-$1.txt
kill $smi
echo "peak MiB: $(sort -n ${OUT:-/tmp/s1152}/mem-$1.txt | tail -1) (idle $(sort -n ${OUT:-/tmp/s1152}/mem-$1.txt | head -1))" >> ${OUT:-/tmp/s1152}/out-$1.txt
cat ${OUT:-/tmp/s1152}/out-$1.txt
