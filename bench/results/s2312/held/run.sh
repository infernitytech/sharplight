#!/bin/bash
# held A/B: main's GDN prefill kernels (toggles 0) vs #2312's, alternating, 2 rounds
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2312/held
cd $(git rev-parse --show-toplevel)
BB=../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench
M=~/models/s1292/Qwen3.8-27B-NVFP4
for round in 1 2; do
  for arm in main new; do
    if [ $arm = main ]; then T="SHARPLIGHT_CONV_TOKENS_NATIVE=0 SHARPLIGHT_DELTA_CHUNK_PREP_NATIVE=0"; else T=""; fi
    nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu --format=csv,noheader,nounits -lms 200 > $S/pw_${arm}_$round.csv &
    PW=$!
    env $T $BB $M --provider cuda --slots 64 --ctx 1100 --batch 2048 --modes greedy --reps 60 --text --mixed 0+1024x2 > $S/pp_${arm}_$round.log 2>&1
    kill $PW
    grep "^| 0 |" $S/pp_${arm}_$round.log | sed "s/^/$arm r$round /"
    sleep 15
  done
done
