#!/bin/bash
# #1274: Qwen3-8B-FP4 dense prompt steps (2,048 and 560 rows) with BatchBench, from the repository root.
# dense.sh <tag> : Qwen3-8B-FP4 prompt steps 8 x 256 (2048 rows) and 8 x 70 (560 rows, partial 128-row tiles)
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
mkdir -p ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1274
for spec in 0+256x8 0+70x8; do
$BB ~/models/hfsnap/Qwen3-8B-FP4 --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $spec > ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1274/d_$1_$spec.txt 2>&1
grep -E "^\| *0 \|" ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1274/d_$1_$spec.txt | cut -c1-90
done
