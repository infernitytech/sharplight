#!/bin/bash
# #1943: BatchBench before / after in one hold — per cell the "before" build (BB_BEFORE) then the "after" build (BB_AFTER), each with
# its per-kernel profile, same flags as profile.sh. usage: BB_BEFORE=<dir> BB_AFTER=<dir> [OUT=...] beforeafter.sh   (repository root)
{
H=$HOME/models/hfsnap; O=${OUT:-bench/results/s1943/ba}; mkdir -p $O
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
declare -A CK=([q8b-fp8]=$H/Qwen3-8B-FP8 [q8b-nvfp4]=$H/Qwen3-8B-FP4 [q8b-awq]=$H/Qwen3-8B-AWQ [e4b-fp8]=$H/gemma-4-E4B-it-FP8-dynamic)
for n in q8b-fp8 q8b-nvfp4 q8b-awq e4b-fp8; do
  for c in "16 4096" "64 1792"; do set -- $c; R=$1; D=$2
    for side in before after; do B=$BB_BEFORE; [ $side = after ] && B=$BB_AFTER
      $B/BatchBench ${CK[$n]} --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text \
        --profile $R --profile-mode greedy --profile-top 80 > $O/${side}_${n}_r${R}_d${D}.txt 2>&1
      echo "$side $n $R: $(grep '^| [0-9]' $O/${side}_${n}_r${R}_d${D}.txt)"
    done
  done
done
exit
}
