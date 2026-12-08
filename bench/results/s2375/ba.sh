#!/bin/bash
# #2375: Qwen3-8B-AWQ decode steps at ROWS x DEPTH, the one-round tiling's fill step on / off (SHARPLIGHT_NATIVE_KQ_FILL=0), alternated
# ROUNDS times; PROFILE=1 adds one --profile run per variant.
# usage: ba.sh <checkpoint dir>   (sharplight repository root; BB: BatchBench built in sharplight-server with -p:SharplightSource=local)
M=$1; R=${ROWS:-16}; D=${DEPTH:-4096}; O=bench/results/s2375/ba; mkdir -p $O
BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
for round in $(seq ${R0:-1} ${ROUNDS:-3}); do
  for fill in 0 1; do
    SHARPLIGHT_NATIVE_KQ_FILL=$fill $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text \
      > $O/fill${fill}_r${R}_d${D}_$round.txt 2>&1
    echo "fill=$fill round $round: $(grep "^| $R " $O/fill${fill}_r${R}_d${D}_$round.txt)"
  done
done
if [ "${PROFILE:-0}" = 1 ]; then
  for fill in 0 1; do
    SHARPLIGHT_NATIVE_KQ_FILL=$fill $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy --reps 30 --text --profile $R --profile-mode greedy \
      > $O/prof_fill${fill}_r${R}_d${D}.txt 2>&1
  done
fi
