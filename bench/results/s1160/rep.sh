#!/bin/bash
cd ~/.mgent/workspaces/sharplight~multi/slot-1/sharplight
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
S=/tmp/sharplight/s1160
for i in 2 3; do for spec in 0+64x8 0+128x8; do
  echo "== mixed $spec main-equivalent ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TMA=0 SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0 $S/mix.sh mm${spec}_$i 2048 $spec | head -1
  echo "== mixed $spec qstore off ($i)"; SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0 $S/mix.sh mq${spec}_$i 2048 $spec | head -1
  echo "== mixed $spec new ($i)"; $S/mix.sh mn${spec}_$i 2048 $spec | head -1
done; done
for T in 16 128; do
  echo "== decode 32 tile $T cp.async, no PDL"; SHARPLIGHT_DISABLE_FEATURES=dependent_launches SHARPLIGHT_NATIVE_FP4_MOE_TILE=$T SHARPLIGHT_NATIVE_FP4_MOE_TMA=0 $S/dec.sh np32_$T 32 | head -1
  echo "== decode 32 tile $T cp.async, no concurrency"; SHARPLIGHT_CUDA_CONCURRENT=0 SHARPLIGHT_NATIVE_FP4_MOE_TILE=$T SHARPLIGHT_NATIVE_FP4_MOE_TMA=0 $S/dec.sh nc32_$T 32 | head -1
done
echo REPDONE
