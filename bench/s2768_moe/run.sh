#!/bin/bash
# usage: run.sh "<K,N,DUAL,X_TOKEN,TT[,extra -D flags separated by :]> ..."; builds then runs each configuration of bench_moe.cu (#2768).
# e.g. run.sh "2048,512,1,1,64,-DQ4D_RF=2:-DQ4D_KS=4:-DQ4D_RT=2 512,2048,0,0,64,-DSKEW=0.8"
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${BIN_DIR:-$HERE/bin}; mkdir -p "$OUT"
NVCC=${NVCC:-$(command -v nvcc || echo "$HOME/.local/cuda-13.2/bin/nvcc")}
for s in $1; do IFS=, read k n d xt t ex <<< "$s"; fl=$(echo "$ex" | tr ':' ' '); tag=$(echo "$s" | sed 's/[,:]/_/g; s/=/~/g; s/[.]/p/g; s#/#^#g')
  b=$OUT/m_$tag
  [ -x "$b" ] || nice -n 15 "$NVCC" -O3 -arch=sm_120 -std=c++17 -ccbin ${NVCC_CCBIN:-g++} -DK=$k -DN=$n -DDUAL=$d -DX_TOKEN=$xt -DTT=$t $fl "$HERE/bench_moe.cu" -o "$b" || continue
  [ "${BUILD_ONLY:-0}" = 1 ] || "$b"
done
