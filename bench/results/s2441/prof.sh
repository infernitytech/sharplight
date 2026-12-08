#!/bin/bash
# #2441: per-kernel profile of one cell (BatchBench greedy + sampled, 20 profiled steps). bb_base / bb_new: BatchBench builds against main / this branch
# (sharplight-server, -p:SharplightSource=local -p:SharplightSourceRoot=<engine checkout> -o ~/scratch/2441/bb_<tag>). Compare with cmp.py base.txt new.txt.
# usage: prof.sh <tag base|new> <name> <model> <rows> <depth>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_SCRATCH=$HOME/scratch/sharplight
T=$1 N=$2 M=$3 R=$4 D=$5
$HOME/scratch/2441/bb_$T/BatchBench "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text \
  --profile $R --profile-mode greedy --profile-top 80 > $HOME/scratch/2441/prof/${T}_${N}_r${R}.txt 2>&1
echo "$T $N $R exit $?"
