#!/bin/bash
# correctness: planar (F4_WP=1) vs blocks for every tile; prints rel err lines
K=${K:-4096}; N=${N:-1024}
for gs in 0 1; do for dual in 0 1; do
 for cfg in "13 16 32 1 4 4 3 0" "16 16 64 1 4 4 2 0" "30 32 64 1 4 4 2 0" "50 64 64 2 4 4 1 0" "150 64 128 2 4 4 1 1" "300 128 128 2 4 4 1 1" "300 128 128 2 4 2 1 0"; do
  set -- $cfg; T=$1 BM=$2 BN=$3 WM=$4 WN=$5 ST=$6 MINB=$7 TMA=$8
  [ $dual = 1 ] && [ $BN = 32 ] && continue
  [ $dual = 0 ] && [ $T = 16 ] && continue
  for wp in 0 1; do
   NVFLAGS="-ccbin g++-15 -DF4_TMA=$TMA -DF4_WP=$wp" bash build.sh gs_$wp $K $N $BM $BN $WM $WN $ST $gs $dual $MINB | grep -i "error\|spill [1-9]"
   echo -n "gs=$gs dual=$dual T=$T tile=${BM}x${BN} tma=$TMA wp=$wp: "; STRIDET=${STRIDET:-1} ./gs_$wp $T | grep -E "gemm rel|bad" | tr '\n' ' '; echo
  done
 done
done; done
