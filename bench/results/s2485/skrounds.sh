#!/bin/bash
# #2485: stream-K (MQN_SK, one block per SM) against whole tiles by rounds of column tiles on the RTX 4090's 128 SMs (pair ring 2 / 4).
# FMTS: "format K" pairs, Q4Z_G128 (62, Qwen3-8B-AWQ, K = 4096) and Q4Z_G32C (161, K = 5120). Dual (gate / up, 64 columns of each per tile)
# at DUAL tiles (default 141 / 154 / 166 / 179 / 192 / 204: 1.1-1.6 rounds; Qwen3-8B's gate / up is N 12288 = 192 tiles), single (128 columns
# per tile) at SINGLE tiles (179 / 192 / 204). BM: token tile rows (64; 128 for 65-128 rows). All configurations of one format and row count
# are compiled at once and run round-robin RUNS times (../s2386/mmq_cmp.sh), so the A/B is interleaved. skrounds.sh [rows ...] (default 33 64)
export CUDA_BIN=${CUDA_BIN:-$HOME/.infernity/vendor/toolchain/cuda-13.3.1/bin} ARCH=${ARCH:-89} RUNS=${RUNS:-3}
H=$(cd "$(dirname "$0")/../s2386" && pwd)/mmq_cmp.sh
FMTS=${FMTS:-62:4096 161:5120}
for f in $FMTS; do fmt=${f%:*}; k=${f#*:}
  for t in ${@:-33 64}; do
    R="-DMQN_FMT=$fmt -DMQN_BM=${BM:-64} -DMQN_WPAIR=2 -DMQN_RWN=4 -DK=$k -DTT=$t"; c=()
    for tiles in ${DUAL-141 154 166 179 192 204}; do b="-DN=$((tiles * 64)) -DMQN_DUAL=1 $R"; c+=("$b" "$b -DMQN_SK=1"); done
    for tiles in ${SINGLE-179 192 204}; do b="-DN=$((tiles * 128)) $R"; c+=("$b" "$b -DMQN_SK=1"); done
    echo "== FMT $fmt K $k BM ${BM:-64} $t rows"; bash $H "${c[@]}"
  done
done
