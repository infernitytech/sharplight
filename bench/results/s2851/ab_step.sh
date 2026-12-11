#!/bin/bash
# #2851: BatchBench 16-row decode step of Qwen3.8-27B-AWQ-INT4 (256 deep, --text greedy, --profile 16 as bench/results/s1021/profile.sh),
# interleaved over variants: old = a BatchBench built against engine a634f5c60 / server 751c2672 (#2288), main = one against engine main
# (beec746a), branch / anything else = NEW; "name:ENV=V,..." sets environment switches. OLD / MAIN / NEW: the BatchBench binaries.
# usage: ab_step.sh <pairs> <variant...>; variant = old | main | main:ENV=V,...
M=$HOME/models/s1292/Qwen3.8-27B-AWQ-INT4; P=$1; shift; O=${OUT:-bench/results/s2851/$(hostname -s)/ab}; mkdir -p $O
OLD=${OLD:?BatchBench built against engine a634f5c60 / server 751c2672 (git worktrees, -p:SharplightSource=local)}
NEW=${NEW:?BatchBench of the branch under test}; MAIN=${MAIN:-$NEW}
for i in $(seq $P); do for v in "$@"; do
  name=${v%%:*}; envs=; [[ $v == *:* ]] && envs=${v#*:}
  bb=$NEW; [ $name = old ] && bb=$OLD; [ $name = main ] && bb=$MAIN
  t=(); IFS=, read -ra kv <<< "$envs"; for e in "${kv[@]}"; do [ -n "$e" ] && t+=("$e"); done
  tag=$(echo "$v" | tr ':=,' '___')
  nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu --format=csv,noheader > $O/$tag.$i.txt
  env "${t[@]}" $bb "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes ${ROWS:-16} --modes greedy --reps 20 --text --profile ${ROWS:-16} --profile-mode greedy \
    --profile-top 60 >> $O/$tag.$i.txt 2>&1
  echo "$tag $i: $(grep -E '^\| 16 ' $O/$tag.$i.txt)"
done; done
