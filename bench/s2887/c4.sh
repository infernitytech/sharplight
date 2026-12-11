#!/bin/bash
# #2887: small prompt tiles (H_CFG 4: H_C4BM x H_C4BN, 2 x 2 warps, H_C4STAGES stages, tensor copies) on the narrow products.
# usage: c4.sh <build dir>   env: SHAPES, ROWS_LIST, TILES ("BMxBNxSTAGES ..."), SECONDS_ (0.5), NVCC, CCBIN, SM
HERE="$(cd "$(dirname "$0")" && pwd)"; S="$HERE/../s500_gemm"; D=${1:?build dir}; mkdir -p "$D"; NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
export SECONDS_=${SECONDS_:-0.5}
L="-lcuda -lnvidia-ml -L$(dirname "$NVCC")/../lib -Xlinker -rpath -Xlinker $(dirname "$NVCC")/../lib"
build() {
  # shellcheck disable=SC2086
  "$NVCC" -ccbin "${CCBIN:-g++-15}" -O3 -arch=sm_"${SM:-120}" -std=c++17 $2 $EXTRA "-DKFILE=\"$HERE/../../src/Sharplight.Shaders/Kernels/gemm_f16_native.cu\"" \
    "$S/bench_sustained.cu" -o "$D/$1" $L > "$D/$1.log" 2>&1 || echo "build $1 failed" >&2; }
SHAPES=${SHAPES:-"2048,512 8192,256 2048,256"}
for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for t in ${TILES:-64x64x4 64x64x6 128x64x4 64x128x4}; do IFS=x read -r bm bn st <<< "$t"; for sk in 0 1; do
    build "k${k}n${n}_t${t}_k${sk}" "-DGK=$k -DGN=$n -DDUAL=0 -DH_CFG=4 -DH_C4BM=$bm -DH_C4BN=$bn -DH_C4STAGES=$st -DH_TMA=1 -DH_SK=$sk" &
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-16}" ]; do wait -n; done; done; done
done; wait
for rows in ${ROWS_LIST:-1000 2048}; do for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for b in "$D"/k${k}n${n}_t*; do case "$b" in *.log) continue ;; esac; ROWS=$rows timeout 30 "$b" 1 "$rows:$(basename "$b")"; done
done; done
