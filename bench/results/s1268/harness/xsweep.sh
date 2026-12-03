#!/bin/bash
# bit-exactness of F4_XS16 against the 8-byte scale copies: every tile (cp.async and tensor-copy), single / dual, NVFP4 / NVFP4_GS,
# blocks / planar weights; each line prints the output hash (FNV-1a of y) of both builds, which must match. Recorded: xsweep.txt (76 / 76).
# bit-exactness: F4_XS16=1 vs 0 on every cp.async tile, plus the TMA tiles unchanged; prints hashes
K=${K:-4096}; N=${N:-1024}
for gs in 0 1; do for wp in 0 1; do for dual in 0 1; do
 for cfg in "13 16 32 1 4 4 3 0" "9 16 64 1 4 4 2 0" "16 16 64 1 4 4 2 0" "30 32 64 1 4 4 2 0" "40 32 64 2 4 2 3 0" "50 64 64 2 4 4 1 0" "150 64 128 2 4 4 1 1" "300 128 128 2 4 4 1 1" "300 128 128 2 4 2 1 0" "77 64 128 2 4 3 1 0"; do
  set -- $cfg; T=$1 BM=$2 BN=$3 WM=$4 WN=$5 ST=$6 MINB=$7 TMA=$8
  [ $dual = 1 ] && [ $BN = 32 ] && continue
  h=""
  for xs in 0 1; do
   NVFLAGS="-DF4_TMA=$TMA -DF4_WP=$wp -DF4_XS16=$((xs && !TMA))" bash build.sh gs_$xs $K $N $BM $BN $WM $WN $ST $gs $dual $MINB | grep -i "error\|spill [1-9]"
   h="$h $(STRIDET=1 ./gs_$xs $T | grep -E "yhash|rel" | awk '{print $2=="rel"?$0:$2}' | tr '\n' ' ')"
  done
  echo "gs=$gs wp=$wp dual=$dual T=$T tile=${BM}x${BN} w=${WM}x${WN} st=$ST tma=$TMA:$h"
 done
done; done; done
