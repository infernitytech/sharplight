#!/bin/bash
# #1237: BatchBench decode steps at 24 / 32 / 64 rows, main and branch builds alternated. usage: run.sh <main checkout> <branch checkout> <model> [rounds]
M=$3; O=$(cd "$(dirname "$0")" && pwd)
for r in $(seq 1 ${4:-2}); do for S in 24 32 64; do for tag in main branch; do
  root=$1; [ $tag = branch ] && root=$2
  dotnet $root/bench/BatchBench/bin/Release/net11.0/BatchBench.dll $M --provider cuda --slots 64 --ctx 512 --depth 300 --sizes $S --modes greedy \
    --reps 40 --text --profile $S --profile-mode greedy > $O/${tag}_${S}_$r.txt 2>&1
  echo "$tag $S r$r: $(grep -E "^\| $S " $O/${tag}_${S}_$r.txt)"
done; done; done
