#!/bin/bash
# #2404: Qwen3.8-27B-AWQ-INT4 shapes on the int8 GEMM's raw ring, sm_120 (RTX PRO 6000), ring variants interleaved per shape
# (bench/results/s2386/mmq_cmp.sh, RUNS rounds round-robin). q4z_g32c (MQN_FMT 161, what the model uploads as): pairs 2 / 4 (the default,
# block slots), pairs 3 / 4 (block slots), pairs 2 / 4 windows (MQN_WBLK=0, the #2361 ring), old ring 3 / 4 (MQN_WPAIR=0).
# Pairs 3 / 5 take windows (odd weight stages) and need 108 KiB on 161: over sm_120's 99 KiB, so it runs on the stored blocks
# (MQN_FMT 61, SHARPLIGHT_Q4Z_COMPACT=0): pairs 2 / 4, pairs 3 / 5, old ring 3 / 4.
# harness.sh [rows ...]   (default 33 64)
export CUDA_BIN=${CUDA_BIN:-$HOME/.local/cuda-13.2/bin} ARCH=${ARCH:-120} RUNS=${RUNS:-3}
H=$(cd "$(dirname "$0")/../s2386" && pwd)/mmq_cmp.sh
declare -A SH=([gateup]="-DK=5120 -DN=17408 -DMQN_DUAL=1" [down]="-DK=17408 -DN=5120 -DMQN_SPLIT=${DOWN_SPLIT:-3}" [in_proj]="-DK=5120 -DN=16384" [out]="-DK=6144 -DN=5120 -DMQN_SPLIT=${OUT_SPLIT:-3}")
for t in ${@:-33 64}; do for s in ${SHAPES:-gateup down in_proj out}; do
  b="${SH[$s]} -DTT=$t -DMQN_BM=64"
  echo "== $s $t rows"
  bash $H "$b -DMQN_WPAIR=2 -DMQN_RXN=2 -DMQN_RWN=4" "$b -DMQN_WPAIR=2 -DMQN_RXN=3 -DMQN_RWN=4" "$b -DMQN_WPAIR=2 -DMQN_RXN=2 -DMQN_RWN=4 -DMQN_WBLK=0" \
    "$b -DMQN_WPAIR=0 -DMQN_RXN=3 -DMQN_RWN=4" \
    "$b -DMQN_FMT=61 -DMQN_WPAIR=2 -DMQN_RXN=2 -DMQN_RWN=4" "$b -DMQN_FMT=61 -DMQN_WPAIR=2 -DMQN_RXN=3 -DMQN_RWN=5" "$b -DMQN_FMT=61 -DMQN_WPAIR=0 -DMQN_RXN=3 -DMQN_RWN=4"
done; done
