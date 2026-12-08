#!/bin/bash
# #2421: per-kernel profile of one decode step size (ROWS, default 64; 1,792 tokens deep), with extra environment for the run; prints the
# step and the dual gate / up pair, down and down's quantize_fp8 per launch.
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> BB=<BatchBench> [ROWS=64] bench/results/s2421/prof.sh <tag> [VAR=value ...]
O=bench/results/s2421/prof; mkdir -p $O
tag=$1; shift; R=${ROWS:-64}; D=${DEPTH:-1792}; f=$O/$tag.txt
env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy --reps 30 --text --profile $R --profile-mode greedy --profile-top 40 > $f 2>&1
echo "$tag: $(grep -E '^\| [0-9]' $f | cut -d'|' -f5)"
grep -E "matmul2 \[2560→10240\]|matmul \[10240→2560\]|10240→2560\] f8e4m3_b128g x→fp8" $f | awk '{printf "   %8.2f us  %s\n", $1*1000/substr($4,1,length($4)-1), $0}' | cut -c1-140
