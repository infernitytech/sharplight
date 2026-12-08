#!/bin/bash
# #617 runs: both models, five configurations. From the sharplight repository root; B points at the built BatchBench.
D=bench/results/s617
for m in hf/Qwen3-8B-FP8 hf/Qwen3.8-27B-FP8; do
  echo "== $m"
  $D/sweep.sh ~/models/$m old:0 s2p0:2,0 s2p2:2,2 s3p3:3,3 s4p4:4,4
done
