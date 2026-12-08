#!/bin/bash
# #2055: compiles configurations of bench/s77_kq/bench_kq.cu (Q4Z_G128 by default, FMT=61 for Q4Z_G32) in parallel, runs them serially.
# usage: kq_sweep.sh T shape "cfg1" "cfg2" ...   shape: gu (Qwen3-8B dual gate / up), dn (down), qkv, o, g1 ([4096 -> 12288] alone),
# odd ([4096 -> 8384]: 131 64-row tiles), odd2 (dual [4096 -> 8352] x 2: 261 tiles). NVCC / ARCH: compiler and -arch (default sm_89).
NVCC=${NVCC:-nvcc}; ARCH=${ARCH:-sm_89}
cd "$(dirname "$0")/../../s77_kq"
T=$1; sh=$2; shift 2; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2055/bin; mkdir -p $B
case $sh in gu) S="-DK=4096 -DN=12288 -DKQ_DUAL=1";; dn) S="-DK=12288 -DN=4096";; qkv) S="-DK=4096 -DN=6144";; o) S="-DK=4096 -DN=4096";;
  g1) S="-DK=4096 -DN=12288";; odd) S="-DK=4096 -DN=8384";; odd2) S="-DK=4096 -DN=8352 -DKQ_DUAL=1";; esac
i=0; for c in "$@"; do i=$((i+1)); $NVCC -O3 -arch=$ARCH -std=c++17 $NVCC_FLAGS $S $c -DKQ_FMT=${FMT:-62} -DKQ_BM=16 -DLAYERS=24 \
  -DKFILE='"../../src/Sharplight.Shaders/Kernels/gemm_kq_native.cu"' bench_kq.cu -o $B/$sh$i 2>&1 | grep -i error & done; wait
i=0; for c in "$@"; do i=$((i+1)); echo -n "[$c] "; $B/$sh$i $T | sed 's/.*isolated/isolated/'; done
