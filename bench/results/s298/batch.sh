#!/bin/bash
# usage: NEW=<this build's BatchBench.dll> MAIN=<main's> batch.sh <gguf>   -> batched decode at 1-8 rows (depth 512), 3 alternated rounds
export PATH=$HOME/.dotnet:$PATH
for r in 1 2 3; do for arm in main new off; do
  dll=$NEW; [ $arm = main ] && dll=$MAIN; e=; [ $arm = off ] && e="SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0"
  echo "== $arm"; env $e dotnet "$dll" "$1" --provider cuda --slots 8 --ctx 1024 --depth 512 --sizes 1,2,4,8 --modes greedy --reps 40 2>&1 | grep -E "^\| [1248] "
done; done
