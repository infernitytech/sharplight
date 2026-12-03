#!/bin/bash
S=/tmp/sharplight/s1160
export SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=0
for spec in 0+32x8 0+48x8; do for i in 1 2; do for t in 32 128; do
  echo "== $spec tile $t ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TILE=$t $S/mix.sh t2_${t}_${spec}_$i 2048 $spec | head -1
done; done; done
echo T2DONE
