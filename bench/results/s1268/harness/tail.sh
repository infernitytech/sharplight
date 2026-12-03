#!/bin/bash
# The 128 x 128 tensor-copy tile's wave tail (dual [4096 -> 12288] x 2, planar NVFP4_GS): µs against rows (whole vs partial last
# rounds of persistent blocks) and against the persistent block count (SMS=, wrap_g.cu), then the SM clock with all SMs vs half.
NVFLAGS="${NVFLAGS:-} -DF4_TMA=1 -DF4_WP=1" bash build.sh g 4096 12288 128 128 2 4 4 1 1 1 | grep -i "error\|spill [1-9]"
for T in 1920 2048 2176; do echo -n "T=$T: "; NOCHECK=1 ./g $T 5 | tail -1; done
for s in 170 160 154 128 85; do echo -n "SMS=$s: "; SMS=$s NOCHECK=1 ./g 2048 5 | tail -1; done
for s in 170 85; do (SMS=$s SUSN=20000 NOCHECK=1 ./g 2048 5 | tail -1 &); sleep 6
 echo -n "SMS=$s clocks: "; nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_throttle_reasons.active --format=csv,noheader; sleep 6; done
