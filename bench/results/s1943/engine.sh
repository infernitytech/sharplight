#!/bin/bash
# #1943: engine-level closed loop on Qwen3-8B-FP8 — N chats at once (1,024-token random-word prompts, 256 greedy tokens each) through
# Sharplight's batching engine (BatchBench --engine, before / after builds) and vLLM's offline engine (vllm_engine.py), 16 and 64 chats.
# usage: BB_BEFORE=<dir> BB_AFTER=<dir> [OUT=...] engine.sh   (repository root)
{
M=$HOME/models/hfsnap/Qwen3-8B-FP8; O=${OUT:-bench/results/s1943/engine}; mkdir -p $O
export PATH=$HOME/.venvs/vllm/bin:/usr/local/cuda/bin:$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet VLLM_USE_FLASHINFER_SAMPLER=0
for N in 16 64; do
  for r in 1 2; do for side in before after; do B=$BB_BEFORE; [ $side = after ] && B=$BB_AFTER
    $B/BatchBench $M --provider cuda --slots $N --ctx 1536 --depth 1024 --sizes 1 --modes greedy --reps 5 --engine $N --gen 256 > $O/sl_${side}_c${N}_r$r.txt 2>&1
    echo "$side c$N r$r: $(grep -i 'completion tok/s' $O/sl_${side}_c${N}_r$r.txt)"
  done; done
  $HOME/.venvs/vllm/bin/python -I bench/results/s1943/vllm_engine.py $M --chats $N --depth 1024 --gen 256 > $O/vllm_c${N}.txt 2>&1
  echo "vllm c$N: $(grep 'vllm engine' $O/vllm_c${N}.txt)"
done
exit
}
