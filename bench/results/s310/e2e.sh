#!/bin/zsh
# e2e.sh <Q8|Q4|L8|G12> <rounds> <variant>...: llama.cpp's simdgroup path (GGML_METAL_TENSOR_DISABLE=1) and Sharplight pp512 on
# the simdgroup-matrix GEMM (SHARPLIGHT_GEMM_TM=0), interleaved; a variant is "base" or SHARPLIGHT_GEMM_SG_MACROS. Uses ../s297/env.sh.
#   ./e2e.sh L8 2 base SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0
export SHARPLIGHT_REPO=${SHARPLIGHT_REPO:-$(git rev-parse --show-toplevel)}
source ${ENV_SH:-$SHARPLIGHT_REPO/bench/results/s297/env.sh}
m=${(P)1}; rounds=$2; shift 2
extra=(); lextra=()
[[ $m == $G12 ]] && extra=(--ctx 8192 --kv-type q8_0) && lextra=(-ctk q8_0 -ctv q8_0)
for r in $(seq $rounds); do
  echo "llama: $(GGML_METAL_TENSOR_DISABLE=1 $LB -m $m -ngl 99 -fa 1 $lextra -p 512 -n 0 -r 3 2>&1 | grep pp512 | awk -F'|' '{print $(NF-1)}')"
  for v in "$@"; do
    [[ $v == base ]] && mv="" || mv=$v
    echo "sl[$v]: $(SHARPLIGHT_GEMM_TM=0 SHARPLIGHT_GEMM_SG_MACROS=$mv sl $m --provider metal $extra --bench 512 2>&1 | grep -E '^prefill')"
  done
done
