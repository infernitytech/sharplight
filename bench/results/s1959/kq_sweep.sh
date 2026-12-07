#!/bin/bash
# #1959: compiles each configuration of bench/s77_kq/bench_kq.cu (Q4Z_G128) in parallel, runs them serially at T rows.
# usage: sweep.sh T "cfg1" "cfg2" ...  (compiles in parallel, runs serially)
export PATH=/usr/local/cuda/bin:$PATH
cd "$(dirname "$0")/../../s77_kq"
KF=${KFILE:-../../src/Sharplight.Shaders/Kernels/gemm_kq_native.cu}
T=$1; shift; i=0; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1959/kq/bin; mkdir -p $B
for c in "$@"; do i=$((i+1)); nvcc -O3 -arch=sm_120 -std=c++17 $c -DKQ_FMT=62 -DLAYERS=24 -DKFILE="\"$KF\"" bench_kq.cu -o $B/b$i 2>&1 | grep -i error & done; wait
i=0; for c in "$@"; do i=$((i+1)); echo -n "[$c] "; $B/b$i $T | sed 's/fmt=62 //; s/ smem=[0-9]*//'; done
