#!/bin/bash
# #2887: every prompt tile configuration of gemm_f16_native.cu (H_CFG 0 / 1 / 3 and the H_CFG 4 candidates of TILES), tile by tile and
# stream-K (the lowering's block count), on Qwen4-35B-A3B's dense shapes at several row counts; input for fit.py.
# usage: all.sh <build dir> > out.txt   env: SHAPES, ROWS_LIST, TILES ("BMxBNxSTAGES ..."), SECONDS_ (0.4), NVCC, CCBIN, SM
HERE="$(cd "$(dirname "$0")" && pwd)"; S="$HERE/../s500_gemm"; D=${1:?build dir}; mkdir -p "$D"; NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
export SECONDS_=${SECONDS_:-0.4}
L="-lcuda -lnvidia-ml -L$(dirname "$NVCC")/../lib -Xlinker -rpath -Xlinker $(dirname "$NVCC")/../lib"
build() {
  # shellcheck disable=SC2086
  "$NVCC" -ccbin "${CCBIN:-g++-15}" -O3 -arch=sm_"${SM:-120}" -std=c++17 $2 $EXTRA "-DKFILE=\"$HERE/../../src/Sharplight.Shaders/Kernels/gemm_f16_native.cu\"" \
    "$S/bench_sustained.cu" -o "$D/$1" $L > "$D/$1.log" 2>&1 || echo "build $1 failed" >&2; }
wait_jobs() { while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-16}" ]; do wait -n; done; }
SHAPES=${SHAPES:-"2048,8192 2048,4096 4096,2048 2048,512 8192,256 2048,256 512,2048"}
for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for sk in 0 1; do
    for c in 0 1 3; do build "k${k}n${n}_c${c}_k${sk}" "-DGK=$k -DGN=$n -DDUAL=0 -DH_CFG=$c -DH_TMA=1 -DH_SK=$sk" & wait_jobs; done
    for t in ${TILES:-64x128x4 64x64x4 128x64x4}; do IFS=x read -r bm bn st <<< "$t"
      build "k${k}n${n}_t${t}_k${sk}" "-DGK=$k -DGN=$n -DDUAL=0 -DH_CFG=4 -DH_C4BM=$bm -DH_C4BN=$bn -DH_C4STAGES=$st -DH_TMA=1 -DH_SK=$sk" & wait_jobs; done
  done
done; wait
for rows in ${ROWS_LIST:-256 512 1000 2048}; do for s in $SHAPES; do k=${s%,*}; n=${s#*,}
  for b in "$D"/k${k}n${n}_*; do case "$b" in *.log) continue ;; esac; ROWS=$rows timeout 30 "$b" 1 "$rows:$(basename "$b")"; done
done; done
