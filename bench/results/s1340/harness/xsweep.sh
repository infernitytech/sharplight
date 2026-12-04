#!/bin/bash
# #1340 bit-exactness: the TMA prompt tiles main (128 x 128, one copy warp), wg (F4_WG) and 256 (256 x 128 with F4_WG) over NVFP4 / NVFP4_GS,
# block / planar weights, single / dual (and dual with F4_QOUT), partial tiles; each line prints the output hash (FNV-1a of y, F4_QOUT: and
# ys) of the three builds, which must match, and the main build's error against the dequantized reference. Recorded: xsweep.txt.
export PATH=$HOME/.local/cuda-13.2/bin:$PATH
K=${K:-1024}; N=${N:-1024}
for gs in 0 1; do for wp in 0 1; do for v in "0 0" "1 0" "1 1"; do set -- $v; dual=$1 q=$2
 F="-ccbin g++-15 -DF4_TMA=1 -DF4_WP=$wp -DF4_QOUT=$q"
 NVFLAGS="$F" bash build.sh xs_main $K $N 128 128 2 4 4 $gs $dual 1 | grep -i "error"
 NVFLAGS="$F -DF4_WG=1" bash build.sh xs_wg $K $N 128 128 2 4 4 $gs $dual 1 | grep -i "error"
 NVFLAGS="$F -DF4_WG=1" bash build.sh xs_256 $K $N 256 128 2 4 3 $gs $dual 1 | grep -i "error"
 for T in 65 200 300 513 1100; do
  h=""; for c in main wg 256; do h="$h $(STRIDET=7 ./xs_$c $T | grep yhash | cut -d' ' -f2)"; done
  e=$(STRIDET=7 ./xs_main $T | grep "rel L2 err vs" | awk '{print $7}')
  set -- $h; ok=$([ "$1" = "$2" ] && [ "$1" = "$3" ] && echo same || echo DIFF)
  echo "gs=$gs wp=$wp dual=$dual qout=$q T=$T:$h $ok err=$e"
 done; done; done; done
