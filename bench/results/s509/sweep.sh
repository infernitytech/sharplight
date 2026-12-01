#!/bin/bash
# benchmarks §NNN (#509): BatchBench greedy steps of one model on CUDA for several environment configurations, one line each
# (per batch size: wall ms min / median, GPU ms min). Run from the repository root after building bench/BatchBench.
# usage: SIZES=1,2,3,4 REPS=100 bench/results/s509/sweep.sh <model> "<label>:<VAR=value ...>" ...
# e.g.   bench/results/s509/sweep.sh ~/models/hfsnap/Qwen3-8B-FP8 "old:SHARPLIGHT_ROW_INVARIANT=4 SHARPLIGHT_MV_XSUM=0" "new:SHARPLIGHT_ROW_INVARIANT=4"
B=${B:-bench/BatchBench/bin/Release/net11.0/BatchBench}
M=$1; shift
for cfg in "$@"; do
  label=${cfg%%:*}; envs=${cfg#*:}
  r=$(env $envs $B $M --slots ${SLOTS:-8} --ctx 2048 --modes greedy --sizes ${SIZES:-1,3,4} --reps ${REPS:-100} --provider cuda 2>&1 | grep '^| [0-9]' | awk -F'|' '{print $2 ":" $5}' | sed 's/; mean.*//' | tr '\n' ' ')
  echo "$label  $r"
done
