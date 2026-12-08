#!/bin/bash
# #2361: mmq_cmp.sh "cfg1" ... : bench/s216_mmq/bench_mmq.cu (Q4Z_G32, ZINT, raw ring) per macro set on sm_89 (ARCH=120 for Blackwell), compiled in parallel, run twice round-robin; prints sustained us (LAYERS weight copies back to back) and the check. e.g. mmq_cmp.sh "-DK=5120 -DN=17408 -DTT=64 -DMQN_BM=64 -DMQN_DUAL=1 -DMQN_WPAIR=2 -DMQN_RWN=4" FMT=-DMQN_FMT=161: the compact blocks.
export PATH=${CUDA_BIN:-/usr/local/cuda/bin}:$PATH  # nvcc 13.x; fedora-ws: a CUDA 13.3 toolkit with host g++-15
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
KF=${KFILE:-$ROOT/src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu}
i=0; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2361/mmqbin; mkdir -p $B
for c in "$@"; do i=$((i+1)); nvcc -ccbin g++-15 -O3 -gencode arch=compute_${ARCH:-89},code=sm_${ARCH:-89} -std=c++17 -DMQN_ZINT=1 -DMQN_RAW=1 -DREPS=50 -DLAYERS=${LAYERS:-6} ${FMT:--DMQN_FMT=61} $c -DKFILE="\"$KF\"" $ROOT/bench/s216_mmq/bench_mmq.cu -o $B/b$i 2>&1 | grep -i " error" & done; wait
for r in 1 2; do i=0; for c in "$@"; do i=$((i+1)); echo "[$c] $($B/b$i | grep -E "sustained|FMT|check|cycles" | tr '\n' ' ')"; done; done
