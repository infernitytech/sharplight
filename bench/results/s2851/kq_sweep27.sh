#!/bin/bash
# #2851: bench/s77_kq/bench_kq.cu on Qwen3.8-27B's q4z_g32c (KQ_FMT 161) shapes at 16 rows: compiles the configurations in parallel, then
# runs them ROUNDS times interleaved (the 300 W cap moves the clocks between runs). sm_120 (RTX PRO 6000) by default.
# usage: kq_sweep27.sh shape "cfg1" "cfg2" ...   shape: gu (dual gate / up [5120 -> 17408] x 2), dn (down [17408 -> 5120]),
# in (in_proj [5120 -> 16384]), out (GDN out_proj [6144 -> 5120]), qkv ([5120 -> 14336]); gu8 / dn8: Qwen3-8B's dual gate / up [4096 -> 12288] x 2 / down [12288 -> 4096] (#2430's RTX 4090 shapes). env: T (16), ROUNDS (3), NVCC, ARCH (sm_120), FMT (161).
NVCC=${NVCC:-nvcc}; ARCH=${ARCH:-sm_120}; T=${T:-16}
cd "$(dirname "$0")/../../s77_kq"
sh=$1; shift; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2851/bin; mkdir -p $B
case $sh in gu) S="-DK=5120 -DN=17408 -DKQ_DUAL=1";; dn) S="-DK=17408 -DN=5120";; in) S="-DK=5120 -DN=16384";; out) S="-DK=6144 -DN=5120";;
  qkv) S="-DK=5120 -DN=14336";; gu8) S="-DK=4096 -DN=12288 -DKQ_DUAL=1";; dn8) S="-DK=12288 -DN=4096";; esac
i=0; for c in "$@"; do i=$((i+1)); $NVCC -O3 -arch=$ARCH -std=c++17 $NVCC_FLAGS $S $c -DKQ_FMT=${FMT:-161} -DKQ_BM=16 -DLAYERS=24 \
  -DKFILE='"../../src/Sharplight.Shaders/Kernels/gemm_kq_native.cu"' bench_kq.cu -o $B/$sh$i 2>&1 | grep -i error & done; wait
for r in $(seq ${ROUNDS:-3}); do i=0; for c in "$@"; do i=$((i+1)); echo -n "$r [$c] "; $B/$sh$i $T | sed 's/.*isolated/isolated/'; done; done
