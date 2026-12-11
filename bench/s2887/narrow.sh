#!/bin/bash
# #2887: the decode form (H_CFG 2, 64-row token tiles, H_DBN 64 / 128 weight rows, H_DKS K slices) on the narrow prompt products
# against cuBLASLt. usage: narrow.sh <build dir>   env: SHAPES, ROWS_LIST, DBNS, DKSS, SECONDS_ (0.5), NVCC, CCBIN, SM
HERE="$(cd "$(dirname "$0")" && pwd)"; S="$HERE/../s500_gemm"; D=${1:?build dir}; mkdir -p "$D"; NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
export SECONDS_=${SECONDS_:-0.5} CUBLAS_ALGOS=${CUBLAS_ALGOS:-16}
L="-lcuda -lnvidia-ml -lcublasLt -L$(dirname "$NVCC")/../lib -Xlinker -rpath -Xlinker $(dirname "$NVCC")/../lib"
build() {
  # shellcheck disable=SC2086
  "$NVCC" -ccbin "${CCBIN:-g++-15}" -O3 -arch=sm_"${SM:-120}" -std=c++17 $2 $EXTRA "-DKFILE=\"$HERE/../../src/Sharplight.Shaders/Kernels/gemm_f16_native.cu\"" \
    "$S/bench_sustained.cu" -o "$D/$1" $L > "$D/$1.log" 2>&1 || echo "build $1 failed" >&2; }
SHAPES=${SHAPES:-"2048,512 8192,256 2048,256"}
for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for b in ${DBNS:-64 128}; do for z in ${DKSS:-1 2 3 4}; do build "k${k}n${n}_d${b}_z${z}" "-DGK=$k -DGN=$n -DDUAL=0 -DH_CFG=2 -DH_DBN=$b -DH_DKS=$z" &
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-16}" ]; do wait -n; done; done; done
done; wait
for rows in ${ROWS_LIST:-1000 2048}; do for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for b in "$D"/k${k}n${n}_d*; do case "$b" in *.log) continue ;; esac; ROWS=$rows timeout 30 "$b" 1 "$rows:$(basename "$b")"; done
done; done
