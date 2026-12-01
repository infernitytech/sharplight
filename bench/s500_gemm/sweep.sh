#!/bin/bash
# Row sweep of gemm_f16_native.cu's prompt forms (H_CFG 0 / 1 / 3, H_TMA and H_SK off / on) on the Llama-3.1-8B shapes
# (docs/benchmarks.md section 270). usage: sweep.sh <build dir> > out.txt   env: ROWS_LIST, SECONDS_ (0.3), NVCC, CCBIN, SM
HERE="$(cd "$(dirname "$0")" && pwd)"; D=${1:?build dir}; mkdir -p "$D"; NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
export SECONDS_=${SECONDS_:-0.3}
build() { # shape K N dual cfg tma sk
  "$NVCC" -ccbin "${CCBIN:-g++-15}" -O3 -arch=sm_"${SM:-120}" -std=c++17 -DGK=$2 -DGN=$3 -DDUAL=$4 -DH_CFG=$5 -DH_TMA=$6 -DH_SK=$7 \
    "-DKFILE=\"$HERE/../../src/Sharplight.Shaders/Kernels/gemm_f16_native.cu\"" "$HERE/bench_sustained.cu" -o "$D/$1_c$5_t$6_k$7" -lcuda -lnvidia-ml > "$D/$1_c$5_t$6_k$7.log" 2>&1; }
for s in "o 4096 4096 0" "q 4096 6144 0" "d 14336 4096 0" "g 4096 14336 1"; do
  for c in 0 1 3; do for t in 0 1; do for k in 0 1; do
    # shellcheck disable=SC2086
    build $s $c $t $k &
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-12}" ]; do wait -n; done
  done; done; done
done; wait
for rows in ${ROWS_LIST:-128 192 256 320 512 768 1024 1536 2048}; do
  for b in "$D"/?_c?_t?_k?; do ROWS=$rows timeout 20 "$b" 1 "$rows:$(basename "$b")"; done
done
