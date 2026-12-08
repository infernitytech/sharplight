#!/bin/bash
# #2191: cmp.sh K N T dual "configA" "configB" ... : builds bench/s77_kq/bench_kq.cu with each set of macros (KQ_FMT from FMT, 61 =
# Q4Z_G32) into the current folder, runs them round-robin three times and prints each one's best sustained us (the GPU's clock under the
# 300 W cap drifts between runs, so variants are compared interleaved). nvcc: the CUDA 13.2 toolkit with gcc 15 (fedora-blackwell).
# A configuration with its own -DKQ_FMT=... overrides FMT (#2382: 61 vs 161 interleaved in one call).
# e.g. cmp.sh 5120 16384 16 0 "-DKQ_BM=16 -DKQ_STAGES=4" "-DKQ_BM=16 -DKQ_STAGES=3 -DKQ_FN=2"
export PATH=~/.local/cuda-13.2/bin:$PATH
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); KF=${KF:-$ROOT/src/Sharplight.Shaders/Kernels/gemm_kq_native.cu}
K=$1; N=$2; T=$3; DUAL=$4; shift 4
bins=()
for c in "$@"; do
  case " $c " in *" -DKQ_FMT="*) fm= ;; *) fm="-DKQ_FMT=${FMT:-61}" ;; esac
  tag=$(echo "$K-$N-$DUAL-$fm-$c-$(md5sum < $KF | cut -c1-6)" | tr -c 'A-Za-z0-9_-' '_')
  [ -x b_$tag ] || nvcc -ccbin g++-15 -O3 -arch=sm_120 -std=c++17 -DK=$K -DN=$N $fm -DKQ_DUAL=$DUAL $c -DKFILE="\"$KF\"" ${BENCH:-$ROOT/bench/s77_kq/bench_kq.cu} -o b_$tag 2>&1 | grep -i error | head -5
  bins+=(b_$tag)
done
declare -A best
for r in 1 2 3; do
  for i in "${!bins[@]}"; do
    out=$(./${bins[$i]} $T | tail -1)
    us=$(echo "$out" | sed -n 's/.*sustained \([0-9.]*\) us.*/\1/p'); err=$(echo "$out" | sed -n 's/.*max err \([0-9.e+-]*\).*/\1/p')
    b=${best[$i]:-999}; best[$i]=$(python3 -c "print(min($b,$us))"); errs[$i]=$err
  done
done
for i in "${!bins[@]}"; do echo "K=$K N=$N T=$T dual=$DUAL [$(echo ${@:$((i+1)):1})]: ${best[$i]} us err ${errs[$i]}"; done
