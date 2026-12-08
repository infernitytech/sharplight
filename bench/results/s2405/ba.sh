#!/bin/bash
# #2405: decode steps of a checkpoint at SIZES rows (DEPTH tokens deep), the int8 GEMM's step-pair copies off (SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WPAIR=0)
# and on, alternated ROUNDS times. usage: ba.sh <checkpoint> <tag>   (sharplight repository root; BB: BatchBench built in sharplight-server
# with -p:SharplightSource=local)
M=$1; T=${2:-run}; D=${DEPTH:-256}; S=${SIZES:-80,128}; MAX=${S##*,}; O=bench/results/s2405/ba; mkdir -p $O
BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
for round in $(seq 1 ${ROUNDS:-3}); do
  for pair in off on; do
    if [ $pair = off ]; then export SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WPAIR=0; else unset SHARPLIGHT_NATIVE_MMQ_MACROS; fi
    $BB "$M" --provider cuda --slots $MAX --ctx $((D + 256)) --depth $D --sizes $S --modes logits --reps 20 --text > $O/${T}_${pair}_$round.txt 2>&1
    echo "$pair round $round:"; grep -E "^\| [0-9]+ " $O/${T}_${pair}_$round.txt
  done
done
