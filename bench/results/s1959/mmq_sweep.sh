#!/bin/bash
# #1959: compiles each configuration of bench/s216_mmq/bench_mmq.cu (Q4Z_G128 by default, FMT=-DMQN_FMT=61 for Q4Z_G32) in parallel, runs them serially.
# usage: mmq_sweep.sh "cfg1" "cfg2" ...  (compiles in parallel, runs serially)  env KFILE
export PATH=/usr/local/cuda/bin:$PATH
cd "$(dirname "$0")/../../s216_mmq"
KF=${KFILE:-../../src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu}
i=0; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1959/mmqbin; mkdir -p $B
for c in "$@"; do i=$((i+1)); nvcc -O3 -gencode arch=compute_120,code=sm_120 -std=c++17 -DMQN_ZINT=1 -DMQN_RAW=1 -DMQN_BM=64 -DTT=64 -DREPS=50 -DLAYERS=6 ${FMT:--DMQN_FMT=62} $c -DKFILE="\"$KF\"" bench_mmq.cu -o $B/b$i 2>&1 | grep -i error & done; wait
i=0; for c in "$@"; do i=$((i+1)); echo "[$c] "; $B/b$i | grep -v "^member" | tr '\n' ' '; echo; done
