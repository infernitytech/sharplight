#!/bin/bash
# #2477: Qwen3.8-27B-AWQ-INT4 (q4z_g32c) int8 GEMMs at 33 / 48 / 64 rows on the RTX PRO 6000's 188 SMs (pair ring 2 / 4, 64-row tiles):
# the lowering's form before #2477 (whole tiles; down / out split 4) against stream-K with summed pieces (MQN_SK 2) on 188 blocks.
# in_proj and the full-attention q / k / v run in the multi-output form (MQN_MULTI) as in the model. bench_mmq.cu via ../s2386/mmq_cmp.sh,
# sustained µs (LAYERS weight copies back to back), interleaved, RUNS rounds.
export CUDA_BIN=${CUDA_BIN:-$HOME/.local/cuda-13.2/bin} ARCH=${ARCH:-120} RUNS=${RUNS:-3}
H=$(cd "$(dirname "$0")/../s2386" && pwd)/mmq_cmp.sh
R="-DMQN_BM=64 -DMQN_WPAIR=2 -DMQN_RWN=4"
for t in ${@:-33 48 64}; do
  echo "== in_proj $t rows"; b="$R -DK=5120 -DN=16384 -DMQN_MULTI=2 -DMULTI_O1=10240 -DMULTI_O2=16384 -DMQN_S0=1 -DMQN_S1=1 -DTT=$t"; bash $H "$b" "$b -DMQN_SK=2"
  echo "== qkv $t rows"; b="$R -DK=5120 -DN=14336 -DMQN_MULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 -DMQN_S0=1 -DMQN_S1=1 -DMQN_S2=1 -DTT=$t"; bash $H "$b" "$b -DMQN_SK=2"
  echo "== down $t rows"; b="$R -DK=17408 -DN=5120 -DTT=$t"; bash $H "$b -DMQN_SPLIT=4" "$b -DMQN_SK=2"
  echo "== out $t rows"; b="$R -DK=6144 -DN=5120 -DTT=$t"; bash $H "$b -DMQN_SPLIT=4" "$b -DMQN_SK=2"
done
