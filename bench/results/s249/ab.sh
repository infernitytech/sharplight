#!/bin/bash
# #445 / benchmarks §249: coherent K-split slices of gemm_kq on Vulkan, main vs branch. usage: ab.sh <main BatchBench> <branch BatchBench> <out dir>
set -u
main=$1; branch=$2; out=$3
for m in Qwen3-8B/Qwen3-8B-Q4_K_M Qwen3-0.6B/Qwen3-0.6B-Q4_K_M; do
  name=$(basename $m)
  run() { $1 ~/models/gguf/$m.gguf --provider vulkan --slots 64 --ctx 1024 --depth 256 --sizes 9,16,32,48,64 --modes greedy --reps 100 ${3:-} > $out/$name-$2.txt 2>&1; }
  run "$main" warm-main; run "$branch" warm-branch
  for pair in 1 2 3; do
    if [ $pair = 2 ]; then run "$branch" branch$pair; run "$main" main$pair; else run "$main" main$pair; run "$branch" branch$pair; fi
  done
  run "$main" prof-main "--profile 16,32,64"; run "$branch" prof-branch "--profile 16,32,64"
done
