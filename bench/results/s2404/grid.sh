#!/bin/bash
# #2404: grid of the 33-64-row Q4Z_G32C GEMMs on the RTX PRO 6000's 188 SMs (default ring: pairs 2 / 4, block slots). The lowering
# (NativeMmqGridSplit / NativeMmqStreamK) gives gate / up (136 column tiles) and in_proj (128) one block per tile: 136 / 128 of 188 SMs,
# no split, no stream-K (that needs more column tiles than SMs); down / out (40 tiles) split 4. Compared: the lowering's grid, stream-K on
# 188 blocks (MQN_SK=1, SKG=188), K split 2, and for down / out split 3 / stream-K. Interleaved, RUNS rounds.
export CUDA_BIN=${CUDA_BIN:-$HOME/.local/cuda-13.2/bin} ARCH=${ARCH:-120} RUNS=${RUNS:-3}
H=$(cd "$(dirname "$0")/../s2386" && pwd)/mmq_cmp.sh
R="-DMQN_BM=64 -DMQN_WPAIR=2 -DMQN_RWN=4"
for t in ${@:-33 64}; do
  echo "== gateup $t rows"; b="-DK=5120 -DN=17408 -DMQN_DUAL=1 -DTT=$t $R"; bash $H "$b" "$b -DMQN_SK=1 -DSKG=188" "$b -DMQN_SPLIT=2"
  echo "== in_proj $t rows"; b="-DK=5120 -DN=16384 -DTT=$t $R"; bash $H "$b" "$b -DMQN_SK=1 -DSKG=188" "$b -DMQN_SPLIT=2"
  echo "== down $t rows"; b="-DK=17408 -DN=5120 -DTT=$t $R"; bash $H "$b -DMQN_SPLIT=4" "$b -DMQN_SPLIT=3" "$b -DMQN_SK=1 -DSKG=188"
  echo "== out $t rows"; b="-DK=6144 -DN=5120 -DTT=$t $R"; bash $H "$b -DMQN_SPLIT=4" "$b -DMQN_SPLIT=3" "$b -DMQN_SK=1 -DSKG=188"
done
