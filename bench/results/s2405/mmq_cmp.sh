#!/bin/bash
# #2405: bench/results/s2361/mmq_cmp.sh for every raw-ring format, with the output hash (bit-identity of the pair form):
# mmq_cmp.sh "cfg1" ... ; FMT=-DMQN_FMT=4|5|62|61|161 (default 4), ZINT=-DMQN_ZINT=1 for the Q4Z formats (default: none), ARCH=89|120.
# Compiled in parallel, run twice round-robin; prints sustained µs (LAYERS weight copies back to back), the check and the hash.
# e.g. FMT=-DMQN_FMT=5 mmq_cmp.sh "-DK=4096 -DN=12288 -DTT=64 -DMQN_BM=64 -DMQN_DUAL=1" "... -DMQN_WPAIR=2 -DMQN_RWN=4"
export PATH=${CUDA_BIN:-/usr/local/cuda/bin}:$PATH  # nvcc 13.x; fedora-ws: a CUDA 13.3 toolkit with host g++-15
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
KF=${KFILE:-$ROOT/src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu}
i=0; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2405/mmqbin; mkdir -p $B
for c in "$@"; do i=$((i+1)); nvcc -ccbin g++-15 -O3 -gencode arch=compute_${ARCH:-89},code=sm_${ARCH:-89} -std=c++17 $ZINT -DMQN_RAW=1 -DREPS=${REPS:-50} -DLAYERS=${LAYERS:-6} ${FMT:--DMQN_FMT=4} $c -DKFILE="\"$KF\"" $ROOT/bench/s216_mmq/bench_mmq.cu -o $B/b$i 2>&1 | grep -i " error" & done; wait
for r in $(seq 1 ${ROUNDS:-2}); do i=0; for c in "$@"; do i=$((i+1)); echo "[$c] $($B/b$i | grep -E "sustained|FMT|check|hash" | sed -e 's/ per launch.*//' -e 's/relative rms [^,]*, //' | tr '\n' ' ')"; done; done
