#!/bin/bash
# #2909: 256-row (wide) against 128-row tiles of the Qwen3.8-27B-NVFP4 prompt GEMMs at a ~1K-row step, energy per launch held at the
# 300 W cap (cap.sh: ~SEC s of back-to-back launches, COOL s pause), arms alternating, two rounds. Binaries: fp8/build.sh with XCAP=1152
# (the step's row capacity of --batch 1152), built by mk.sh: qkv / in / o with and without F8N_WIDE; fp4: dual gate / up with F4_QOUT and down,
# 256 x 128 (wide) / 128 x 128 (narrow) tiles, F4_TMA F4_WP F4_WG. usage: tiles.sh > tiles.txt
export SEC=${SEC:-6} COOL=${COOL:-12}
for r in 1 2; do for T in 1024 1016; do
  echo "# round $r T=$T $(date +%H:%M) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
  for g in fp4/gu fp4/dn fp8/in fp8/qkv fp8/o; do
    if [ $r = 1 ]; then arms="w n"; else arms="n w"; fi
    for a in $arms; do (cd ${g%/*} && bash cap.sh ./${g#*/}_$a $T ${g}_$a); done
  done
done; done
