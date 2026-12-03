#!/bin/bash
cd ~/.mgent/workspaces/sharplight~multi/slot-1/sharplight
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
S=/tmp/sharplight/s1160
for i in 1 2; do
  echo "== prompt main-equivalent ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TMA=0 SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0 $S/mix.sh fm$i 2048 0+256x8 | head -1
  echo "== prompt new ($i)"; $S/mix.sh fn$i 2048 0+256x8 | head -1
done
for R in 16 64; do for i in 1 2; do
  echo "== decode $R main-equivalent ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TMA=0 $S/dec.sh fm${R}_$i $R | head -1
  echo "== decode $R new ($i)"; $S/dec.sh fn${R}_$i $R | head -1
done; done
for R in 32 64; do for T in 16 32 128; do for M in 0 128; do
  echo "== decode $R tile $T tma<=$M"; SHARPLIGHT_NATIVE_FP4_MOE_TILE=$T SHARPLIGHT_NATIVE_FP4_MOE_TMA=$M $S/dec.sh sw${R}_${T}_$M $R | head -1
done; done; done
for spec in 0+32x8 0+64x8 0+128x8; do
  echo "== mixed $spec main-equivalent"; SHARPLIGHT_NATIVE_FP4_MOE_TMA=0 SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0 $S/mix.sh mm$spec 2048 $spec | head -1
  echo "== mixed $spec new"; $S/mix.sh mn$spec 2048 $spec | head -1
done
echo FINALDONE
