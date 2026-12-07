#!/bin/bash
# #1959: before (BEFORE: a BatchBench built against main 7cab46d6) / after (AFTER: against issue-1959), alternated in two rounds.
# usage: BEFORE=... AFTER=... ba.sh <checkpoint> <name> <slots> <depth> <sizes>   (BatchBench of sharplight-server, -p:SharplightSource=local)
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
M=$1; N=$2; S=$3; D=$4; Z=$5; O=${OUT:-bench/results/s1959/ba}; mkdir -p $O
for r in 1 2; do for b in before after; do
  if [ $b = before ]; then BB=$BEFORE; else BB=$AFTER; fi
  $BB $M --provider cuda --slots $S --ctx $((D+256)) --depth $D --sizes $Z --modes greedy,sampled --reps 30 --text > $O/${b}_${N}_s${S}_r$r.txt 2>&1
  echo "$b r$r: $(grep -E '^\| [0-9]' $O/${b}_${N}_s${S}_r$r.txt | cut -d'|' -f2,5 | tr '\n' ' ')"
done; done
