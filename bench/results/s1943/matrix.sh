#!/bin/bash
# #1943: the decode-step matrix — 4 checkpoints x (16 rows at 4,096 tokens, 64 rows at 1,792 tokens: 64 x 4K f16 KV does not fit the
# 32 GB card on either engine). usage: [OUT=...] [ONLY=sl|vllm] [MODELS="q8b-fp8 ..."] matrix.sh   (repository root)
{
H=$HOME/models/hfsnap
declare -A CK=([q8b-fp8]=$H/Qwen3-8B-FP8 [q8b-nvfp4]=$H/Qwen3-8B-FP4 [q8b-awq]=$H/Qwen3-8B-AWQ [e4b-fp8]=$H/gemma-4-E4B-it-FP8-dynamic)
for n in ${MODELS:-q8b-fp8 q8b-nvfp4 q8b-awq e4b-fp8}; do
  ROWS=16 DEPTH=4096 bench/results/s1943/profile.sh $n ${CK[$n]}
  ROWS=64 DEPTH=1792 bench/results/s1943/profile.sh $n ${CK[$n]}
done
exit
}
