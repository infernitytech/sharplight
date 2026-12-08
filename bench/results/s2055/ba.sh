#!/bin/bash
# #2055: Qwen3-8B-AWQ decode steps at ROWS x DEPTH, pair copies on / off (SHARPLIGHT_NATIVE_KQ_PAIRS=0), alternated ROUNDS times.
# usage: ba.sh <checkpoint dir>   (sharplight repository root; BB: BatchBench built in sharplight-server with -p:SharplightSource=local)
M=$1; R=${ROWS:-16}; D=${DEPTH:-4096}; O=bench/results/s2055/ba; mkdir -p $O
BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
for round in $(seq ${R0:-1} ${ROUNDS:-2}); do
  for pairs in 0 1; do
    SHARPLIGHT_NATIVE_KQ_PAIRS=$pairs $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text \
      > $O/pairs${pairs}_r${R}_d${D}_$round.txt 2>&1
    echo "pairs=$pairs round $round: $(grep "^| $R " $O/pairs${pairs}_r${R}_d${D}_$round.txt)"
  done
done
