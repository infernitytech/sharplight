#!/bin/bash
export DOTNET_ROOT=~/.local/share/dotnetup/dotnet PATH=~/.local/share/dotnetup/dotnet:$PATH
M=~/models/hfsnap/gemma-4-E4B-it-FP8-dynamic; O=~/scratch/2101/ab; mkdir -p $O
for R in 64 16; do D=$([ $R = 64 ] && echo 1792 || echo 4096)
for i in 1 2 3; do for v in base new; do
  ~/scratch/2101/bb_$v/BatchBench $M --provider cuda --slots $R --ctx $((D+256)) --depth $D --sizes $R --modes greedy --reps 30 --text > $O/${v}_r${R}_$i.txt 2>&1
  echo "$v r$R round $i: $(grep -E "^\| $R " $O/${v}_r${R}_$i.txt)"
done; done; done
