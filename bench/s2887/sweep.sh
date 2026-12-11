#!/bin/bash
# #2887: Qwen4-35B-A3B's dense f16 prompt GEMMs — gemm_f16_native.cu's prompt forms (H_CFG 0 / 1 / 3, H_TMA, H_SK off / on) against
# cuBLASLt (bf16 out, fastest of CUBLAS_ALGOS heuristic candidates), sustained at the power cap (bench/s500_gemm/bench_sustained.cu).
# usage: sweep.sh <build dir> > out.txt   env: SHAPES ("K,N ..."), ROWS_LIST, SECONDS_ (0.5), CUBLAS_ALGOS (16), NVCC, CCBIN, SM, EXTRA (nvcc flags)
HERE="$(cd "$(dirname "$0")" && pwd)"; S="$HERE/../s500_gemm"; D=${1:?build dir}; mkdir -p "$D"; NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
export SECONDS_=${SECONDS_:-0.5} CUBLAS_ALGOS=${CUBLAS_ALGOS:-16}
L="-lcuda -lnvidia-ml -lcublasLt -L$(dirname "$NVCC")/../lib -Xlinker -rpath -Xlinker $(dirname "$NVCC")/../lib"
build() { # name flags
  # shellcheck disable=SC2086
  "$NVCC" -ccbin "${CCBIN:-g++-15}" -O3 -arch=sm_"${SM:-120}" -std=c++17 $2 $EXTRA "-DKFILE=\"$HERE/../../src/Sharplight.Shaders/Kernels/gemm_f16_native.cu\"" \
    "$S/bench_sustained.cu" -o "$D/$1" $L > "$D/$1.log" 2>&1 || echo "build $1 failed" >&2; }
SHAPES=${SHAPES:-"2048,8192 2048,4096 4096,2048 2048,512 8192,256 2048,256 512,2048"}
for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  build "k${k}n${n}_cublas" "-DGK=$k -DGN=$n -DDUAL=0 -DCUBLAS" &
  for c in ${CFGS:-0 1 3}; do for sk in 0 1; do build "k${k}n${n}_c${c}_k${sk}" "-DGK=$k -DGN=$n -DDUAL=0 -DH_CFG=$c -DH_TMA=1 -DH_SK=$sk" &
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-16}" ]; do wait -n; done; done; done
done; wait
for rows in ${ROWS_LIST:-1000 2048}; do for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for b in "$D"/k${k}n${n}_*; do case "$b" in *.log) continue ;; esac; ROWS=$rows timeout 30 "$b" 1 "$rows:$(basename "$b")"; done
done; done
