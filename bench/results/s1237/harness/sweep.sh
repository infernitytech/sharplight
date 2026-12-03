#!/bin/bash
# sweep.sh kernel T BM BN WM WN STAGES MINB   (env: KK (4096), NN (12288), DUAL (1), GS (1), WP (1), MULTI (0), O1, O2, NVCC, CCBIN)
# Prints "<config> T<T>: <min us of 3 x 2000 launches>". Binaries are cached by configuration (s_*).
k=$1 T=$2 BM=$3 BN=$4 WM=$5 WN=$6 ST=$7 MB=$8
NVCC=${NVCC:-nvcc}; CC=${CCBIN:+-ccbin $CCBIN}
KK=${KK:-4096} NN=${NN:-12288} DUAL=${DUAL:-1} GS=${GS:-1} WP=${WP:-1} MULTI=${MULTI:-0}
mx=""; [ "$MULTI" != 0 ] && mx="-DMULTI=$MULTI -DMULTI_O1=$O1 -DMULTI_O2=$O2"
o=s_${k%.cu}_${KK}_${NN}_${DUAL}_${MULTI}_${GS}${WP}_${BM}_${BN}_${WM}_${WN}_${ST}_${MB}
[ -f $o ] || $NVCC -O3 $CC -gencode arch=compute_120f,code=sm_120f -DKFILE="\"$k\"" -DK=$KK -DN=$NN -DY_STRIDE=$NN \
  -DF4_BM=$BM -DF4_BN=$BN -DF4_WM=$WM -DF4_WN=$WN -DF4_STAGES=$ST -DF4_MINB=$MB -DF4_GS=$GS -DF4_WP=$WP -DDUAL=$DUAL $mx \
  -o $o bench.cu -Xptxas -v 2>&1 | grep -E "error|spill" | grep -v " 0 bytes spill"
[ -f $o ] || { echo "$o: build failed"; exit 1; }
[ -n "$BUILD_ONLY" ] && exit 0
echo "K$KK N$NN dual$DUAL multi$MULTI ($BM,$BN,$WM,$WN,$ST,$MB) T$T: $(./$o $T 2000 | sort -n | head -1)"
