#!/bin/bash
# arm main: BatchBench built from worktrees of both repositories at origin/main (-p:SharplightSource=local -p:SharplightSourceRoot=<engine worktree>), MAIN_SERVER = its server worktree
# held A/B: main's GDN prefill kernels vs #2437's, alternating, 2 rounds; $1 = mixed spec (default 0+1024x2), $2 = tag
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2437/held; mkdir -p $S; M=${1:-0+1024x2}; TAG=${2:-pp}
cd $(git rev-parse --show-toplevel)
MODEL=~/models/s1292/Qwen3.8-27B-NVFP4
for round in ${ROUNDS:-1 2}; do
  for arm in main new; do
    if [ $arm = main ]; then BB=${MAIN_SERVER:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2437/wt/sharplight-server}/bench/BatchBench/bin/Release/net11.0/BatchBench; else BB=../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench; fi
    nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu --format=csv,noheader,nounits -lms 200 > $S/pw_${TAG}_${arm}_$round.csv &
    PW=$!
    $BB $MODEL --provider cuda --slots 64 --ctx 1100 --batch 2048 --modes greedy --reps 60 --text --mixed $M > $S/${TAG}_${arm}_$round.log 2>&1
    kill $PW
    grep "^| 0 |" $S/${TAG}_${arm}_$round.log | sed "s/^/$arm r$round /"
    sleep 15
  done
done
