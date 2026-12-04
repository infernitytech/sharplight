#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
S=/tmp/sharplight/s1160
P=bench/PplBench/bin/Release/net11.0/PplBench
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4
ppl() { echo "== ppl $1"; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens 8192 2>&1 | grep -E "predictions"; }
ppl "chunk 2048 default" X=1
ppl "chunk 2048 store off" SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=0
ppl "chunk 2048 tile 32" SHARPLIGHT_NATIVE_FP4_MOE_TILE=32
for spec in 0+64x8 0+128x8 0+256x8; do for i in 1 2; do
  echo "== $spec tile 32 ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TILE=32 $S/mix.sh x32_${spec}_$i 2048 $spec | head -1
  echo "== $spec tile 128 cp.async, no store ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TILE=128 SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=0 $S/mix.sh x128_${spec}_$i 2048 $spec | head -1
  echo "== $spec tile 128 cp.async + store ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TILE=128 SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=1 $S/mix.sh x128q_${spec}_$i 2048 $spec | head -1
  echo "== $spec tile 128 tma + store ($i)"; SHARPLIGHT_NATIVE_FP4_MOE_TILE=128 SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=1 SHARPLIGHT_NATIVE_FP4_MOE_TMA=128 $S/mix.sh x128tq_${spec}_$i 2048 $spec | head -1
done; done
echo FIXDONE
