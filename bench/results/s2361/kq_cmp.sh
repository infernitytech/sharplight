#!/bin/bash
# #2361: kq_cmp.sh K N T dual "cfgA" "cfgB" ... : bench/results/s2191/cmp.sh for sm_89 (ARCH=120 for Blackwell): bench/s77_kq/bench_kq.cu per macro set, three round-robin runs, best sustained us.
export PATH=${CUDA_BIN:-/usr/local/cuda/bin}:$PATH  # nvcc 13.x; fedora-ws: a CUDA 13.3 toolkit with host g++-15
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}; KF=${KF:-$ROOT/src/Sharplight.Shaders/Kernels/gemm_kq_native.cu}
K=$1; N=$2; T=$3; DUAL=$4; shift 4
bins=()
for c in "$@"; do
  tag=$(echo "$K-$N-$DUAL-$c-$(md5sum < $KF | cut -c1-6)" | tr -c 'A-Za-z0-9_-' '_')
  [ -x b_$tag ] || nvcc -ccbin g++-15 -O3 -arch=sm_${ARCH:-89} -std=c++17 -DK=$K -DN=$N -DKQ_FMT=${FMT:-61} -DKQ_DUAL=$DUAL $c -DKFILE="\"$KF\"" ${BENCH:-$ROOT/bench/s77_kq/bench_kq.cu} -o b_$tag 2>&1 | grep -i error | head -5 &
  bins+=(b_$tag)
done
wait
declare -A best
for r in 1 2 3; do
  for i in "${!bins[@]}"; do
    out=$(./${bins[$i]} $T | tail -1)
    us=$(echo "$out" | sed -n 's/.*sustained \([0-9.]*\) us.*/\1/p'); err=$(echo "$out" | sed -n 's/.*max err \([0-9.e+-]*\).*/\1/p')
    b=${best[$i]:-999}; best[$i]=$(python3 -c "print(min($b,${us:-999}))"); errs[$i]=$err; last[$i]=$out
  done
done
for i in "${!bins[@]}"; do echo "K=$K N=$N T=$T dual=$DUAL [$(echo ${@:$((i+1)):1})]: ${best[$i]} us err ${errs[$i]}  | ${last[$i]:0:120}"; done
