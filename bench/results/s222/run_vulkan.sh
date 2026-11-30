#!/bin/bash
# The before / after checkouts are worktrees in ~/scratch/s454. Two rounds, order swapped in round 2; builds: before (fc5c36bc9 + the #420 tests), after (92b720037), main (merged main).
export SHARPLIGHT_VK_DEVICES=1 SHARPLIGHT_ZIMAGE_F16=vulkan SHARPLIGHT_TEST_LOG=1
MAIN=$1; OUT=$2; mkdir -p $OUT
dll() { echo $1/tests/Sharplight.ImageGeneration.Tests/bin/Release/net11.0/Sharplight.ImageGeneration.Tests.dll; }
for size in 512 1024; do for r in 1 2; do
  order="before after main"; [ $r = 2 ] && order="main after before"
  for b in $order; do
    d=~/scratch/s454/$b; [ $b = main ] && d="$MAIN"
    SHARPLIGHT_ZIMAGE_F16_SIZE=$size systemd-run --user --scope -q -p MemoryMax=50G -p MemorySwapMax=0 dotnet "$(dll "$d")" -method "*ZImageMarkedPrecisionTests*" -diagnostics > $OUT/zimage-vulkan-$size-$b-r$r.log 2>&1
    nvidia-smi -i 1 --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
    grep -hE 'relative RMS|Total:' $OUT/zimage-vulkan-$size-$b-r$r.log
  done; done; done
