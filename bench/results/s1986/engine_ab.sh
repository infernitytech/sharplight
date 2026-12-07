#!/bin/bash
# #1986: BatchBench (sharplight-server, built with -p:SharplightSource=local) one prompt step of R rows on Qwen3-8B-FP4, CUDA profile,
# with the defaults (<label>), the stream-K split cost the tile choice assumes set to #1961's 0.25 (<label>-c0.25; SHARPLIGHT_NATIVE_FP4_SK_COST)
# and SK off (<label>-off); two passes. VARIANTS="x -off" picks some (x = the defaults). usage: LABEL=branch engine_ab.sh [rows...]
# (The main-c0.5 files: #1961's lowering with the cost at 0.5, the F4_SK tail then compiled into every 128- / 256-row tile.)
cd "$(dirname "$0")/../../.."
O=bench/results/s1986/step; mkdir -p $O; BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
M=${M:-$HOME/models/hf/Qwen3-8B-FP4}; ROWS=${*:-1792 2048 3584 5120}
for pass in 1 2; do for R in $ROWS; do for v in ${VARIANTS:-x -c0.25 -off}; do
  case $v in -off) e="SHARPLIGHT_NATIVE_FP4_SK=0";; -c*) e="SHARPLIGHT_NATIVE_FP4_SK_COST=${v#-c}";; *) v=""; e="SHARPLIGHT_NATIVE_FP4_SK=1";; esac
  echo "loadavg $(cat /proc/loadavg)" >> $O/r${R}_${LABEL:-branch}$v.txt
  env $e $BB $M --provider cuda --slots 1 --ctx $((R + 256)) --batch $R --modes greedy --reps 6 --text --mixed 0+${R}x1 --profile 0 \
    --profile-top 16 >> $O/r${R}_${LABEL:-branch}$v.txt 2>&1
done; done; done
