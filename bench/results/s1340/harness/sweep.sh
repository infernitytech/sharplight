#!/bin/bash
# #1340: the TMA prompt tiles at the Qwen3.8-27B MLP shapes (planar NVFP4_GS): main = 128 x 128 with one copy warp (4 stages), wg = the same
# tile with a producer warpgroup (F4_WG), 256 = 256 x 128 with F4_WG (3 stages). Sustained µs (back-to-back launches, at the 300 W cap),
# NVML energy per launch, SM clock, cold best µs and the output hash (must match across tiles). usage: ./sweep.sh > sweep.txt
export PATH=$HOME/.local/cuda-13.2/bin:$PATH
B="-ccbin g++-15 -DF4_TMA=1 -DF4_WP=1"
NVFLAGS="$B -DF4_QOUT=1" bash build.sh gu_main 5120 17408 128 128 2 4 4 1 1 1 > /dev/null
NVFLAGS="$B -DF4_QOUT=1 -DF4_WG=1" bash build.sh gu_wg 5120 17408 128 128 2 4 4 1 1 1 > /dev/null
NVFLAGS="$B -DF4_QOUT=1 -DF4_WG=1" bash build.sh gu_256 5120 17408 256 128 2 4 3 1 1 1 > /dev/null
NVFLAGS="$B" bash build.sh dn_main 17408 5120 128 128 2 4 4 1 0 1 > /dev/null
NVFLAGS="$B -DF4_WG=1" bash build.sh dn_wg 17408 5120 128 128 2 4 4 1 0 1 > /dev/null
NVFLAGS="$B -DF4_WG=1" bash build.sh dn_256 17408 5120 256 128 2 4 3 1 0 1 > /dev/null
for T in ${ROWS:-512 1024 1536 2048 3072 4096}; do
 n=$((3000000 / T))
 for r in 1 2; do for k in gu dn; do for c in main wg 256; do
  h=$(NOCHECK=1 ./${k}_$c $T 0 | grep yhash | cut -d' ' -f2)
  echo "$k T=$T $c hash=$h $(SUSN=$n NOCHECK=1 ./${k}_$c $T 5 | tail -1)"
 done; done; done
done
