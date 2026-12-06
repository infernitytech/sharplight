#!/bin/bash
# #1944 same-hour prefill table (bench/s1251_matrix.sh protocol: ppN of N random tokens, 2,048 rows per pass, REPS 3) on Qwen3-8B-FP4 / -FP8,
# vLLM and Sharplight (defaults, then SHARPLIGHT_RESIDUAL_BF16=0), then the 8,192-row step A/B of BatchBench.
cd "$(dirname "$0")/../../.."
O=$PWD/bench/results/s1944/same; mkdir -p $O; export CTXS="512 4096 8192 32768" REPS=3 OUT_DIR=$O VLLM_VENV=$HOME/.venvs/vllm
for m in FP4 FP8; do
  n=qwen8b-$(echo $m | tr A-Z a-z)
  bench/s1251_matrix.sh vllm $n $HOME/models/hf/Qwen3-8B-$m
  bench/s1251_matrix.sh sharplight-cuda $n $HOME/models/hf/Qwen3-8B-$m
  SHARPLIGHT_RESIDUAL_BF16=0 bench/s1251_matrix.sh sharplight-cuda $n-res32 $HOME/models/hf/Qwen3-8B-$m
done
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
for m in FP4 FP8; do for v in 0 1 0 1; do
  SHARPLIGHT_RESIDUAL_BF16=$v $BB $HOME/models/hf/Qwen3-8B-$m --provider cuda --slots 1 --ctx 8448 --batch 8192 --modes greedy --reps 6 --text \
    --mixed 0+8192x1 --profile 0 --profile-top 16 >> $O/step8192_${m}_res$v.txt 2>&1
done; done
echo ALLDONE
