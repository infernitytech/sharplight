#!/bin/bash
# #2404: stream-K (MQN_SK, 188 blocks) against whole tiles by rounds of column tiles on the RTX PRO 6000's 188 SMs (pairs 2 / 4, q4z_g32c,
# K = 5120): dual N 17408 / 18048 / 19200 (272 / 282 / 300 tiles: 1.45 / 1.50 / 1.60 rounds), single N 34816 / 36096 (272 / 282). RUNS rounds.
export CUDA_BIN=${CUDA_BIN:-$HOME/.local/cuda-13.2/bin} ARCH=${ARCH:-120} RUNS=${RUNS:-3}
H=$(cd "$(dirname "$0")/../s2386" && pwd)/mmq_cmp.sh
R="-DMQN_BM=64 -DMQN_WPAIR=2 -DMQN_RWN=4 -DK=5120"
for t in ${@:-33 64}; do
  for n in 17408 18048 19200; do echo "== dual N $n $t rows"; b="-DN=$n -DMQN_DUAL=1 -DTT=$t $R"; bash $H "$b" "$b -DMQN_SK=1 -DSKG=188"; done
  for n in 34816 36096; do echo "== single N $n $t rows"; b="-DN=$n -DTT=$t $R"; bash $H "$b" "$b -DMQN_SK=1 -DSKG=188"; done
done
