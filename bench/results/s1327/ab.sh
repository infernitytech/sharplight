#!/bin/bash
# #1327: #1300's bf16 z gate / conv input on Qwen3.8-27B-FP8 (RTX PRO 6000), 2,048-row prompt step (8 prompts of 256), 3 alternated runs
# per setting. usage: ab.sh <Qwen3.8-27B-FP8 dir>   (run from the repository root, GPU idle); summary: summarize.py
{
M=$1; O=${OUT:-bench/results/s1327/prof}; mkdir -p $O
BB=${BB:-bench/BatchBench/bin/Release/net11.0/BatchBench}
run() { $BB "$M" --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 \
  --profile 0 --profile-top 60 "${@:2}" > $O/$1.txt 2>&1; }
for r in 1 2 3; do
  for v in 0 1; do run z${v}_r$r --toggle SHARPLIGHT_GEMM_OUT_BF16=$v; done
done
for r in 1 2 3; do
  for v in 0 1; do run red_conv${v}_r$r --toggle SHARPLIGHT_MATRIX_PRECISION=reduced --toggle SHARPLIGHT_CONV_IN_BF16=$v; done
done
echo done
exit
}
