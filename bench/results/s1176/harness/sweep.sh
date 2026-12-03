#!/bin/bash
# sweep.sh kernel T BN WN STAGES MINB [GS]
export PATH=$HOME/.local/cuda-13.2/bin:$PATH
k=$1 T=$2 BN=$3 WN=$4 ST=$5 MB=$6 GS=${7:-1} BM=${BM:-16} WM=${WM:-1}
o=s_${k%.cu}_${KK:-4096}_${NN:-12288}_${DUAL:-1}_${BM}_${BN}_${WN}_${ST}_${MB}_${GS}
[ -f $o ] || nvcc -O3 -ccbin g++-15 -gencode arch=compute_120f,code=sm_120f -DKFILE="\"$k\"" -DK=${KK:-4096} -DN=${NN:-12288} -DY_STRIDE=${NN:-12288} -DF4_BM=$BM -DF4_BN=$BN -DF4_WM=$WM -DF4_WN=$WN -DF4_STAGES=$ST -DF4_MINB=$MB -DF4_GS=$GS -DDUAL=${DUAL:-1} -o $o bench.cu -Xptxas -v 2>&1 | grep -E "error|spill" | grep -v " 0 bytes spill" 
echo "$k BM$BM BN$BN WN$WN ST$ST MB$MB GS$GS T$T PAD${PAD:-0}: $(./$o $T 2000 | sort -n | head -1)"
