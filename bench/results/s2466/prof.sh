#!/bin/bash
# #2466 (after #2421's prof.sh): per-kernel profile of one decode step size (ROWS, default 64; DEPTH tokens deep, default 1,792) with extra
# environment for the run; prints the step and the dual gate / up pair, down and down's quantize_fp8 per launch (µs = sum / launches).
# usage (repository root): M=<FP8 checkpoint> BB=<BatchBench> H=<hidden> I=<intermediate> [ROWS=64] bench/results/s2466/prof.sh <tag> [VAR=value ...]
#   Gemma 4 E4B: H=2560 I=10240; Qwen3-8B: H=4096 I=12288
O=bench/results/s2466/prof; mkdir -p $O
tag=$1; shift; R=${ROWS:-64}; D=${DEPTH:-1792}; f=$O/$tag.txt
env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy --reps 30 --text --profile $R --profile-mode greedy --profile-top 40 > $f 2>&1
echo "$tag: $(grep -E '^\| [0-9]' $f | cut -d'|' -f5)"
grep -E "matmul2 \[$H→$I\]|matmul \[$I→$H\]|$I→$H\] f8e4m3_b128g x→fp8" $f | awk '{n=substr($4,1,length($4)-1); printf "   %8.2f us  %s\n", $1*1000/n, $0}' | cut -c1-230
