#!/bin/bash
# sustained / best µs, blocks (wp=0) vs planar (wp=1); tiles of NativeFp4Tile
GS=${GS:-1}
run(){ K=$1 N=$2 dual=$3 T=$4; shift 4; BM=$1 BN=$2 WM=$3 WN=$4 ST=$5 MINB=$6 TMA=$7
 for wp in 0 1; do NVFLAGS="-ccbin g++-15 -DF4_TMA=$TMA -DF4_WP=$wp" bash build.sh gp $K $N $BM $BN $WM $WN $ST $GS $dual $MINB | grep -i "error\|spill [1-9]"
  echo -n "K=$K N=$N dual=$dual T=$T gs=$GS wp=$wp: "; ./gp $T 5 | tail -1; done; }
for T in 16 32 64 128 256 1024; do
 case $T in 16) c="16 64 1 4 4 2 0";; 32) c="32 64 1 4 4 2 0";; 64) c="64 64 2 4 4 1 0";; 128) c="64 128 2 4 4 1 1";; *) c="128 128 2 4 4 1 1";; esac
 run 4096 12288 1 $T $c; done
for s in "4096 12288 1" "12288 4096 0" "4096 6144 0" "4096 4096 0"; do run $s 2048 128 128 2 4 4 1 1; done
for s in "12288 4096 0" "4096 6144 0"; do run $s 16 16 32 1 4 4 3 0; run $s 64 64 64 2 4 4 1 0; done
