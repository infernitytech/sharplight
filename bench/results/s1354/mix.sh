#!/bin/bash
# #1354: one Qwen3-30B-A3B-NVFP4 prompt step (BatchBench --mixed, 8 slots) with the serialized profile; extra args are env settings.
# usage (repo root): bench/results/s1354/mix.sh <tag> <spec, e.g. 0+256x8> [VAR=VALUE ...]
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1354; mkdir -p $S
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
tag=$1; spec=$2; shift 2
env "$@" $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $spec --profile 0 --profile-top 30 > $S/m_$tag.txt 2>&1
echo "== $tag $spec $*"
grep -E "^\| *0 \|" $S/m_$tag.txt | cut -c1-90
grep -E "GPU time|gemm_fp4_native|quantize|RmsNorm" $S/m_$tag.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}'
