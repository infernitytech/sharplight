#!/bin/bash
# #2477: Qwen3.8-27B-AWQ-INT4 decode steps on the RTX PRO 6000 (sharplight-server BatchBench built with -p:SharplightSource=local),
# stream-K with summed pieces under one round (MQN_SK 2, default) against SHARPLIGHT_NATIVE_MMQ_SK_PIECES=0 (whole tiles / K split, as
# before), round-robin RUNS rounds. PROFILE=1: one profiled 48- and 64-row decode per configuration (as ../s2404/step.sh).
# step.sh <model dir> <out dir>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BB="dotnet $ROOT/../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench.dll"
M=$1; O=$2; mkdir -p $O; CFGS=${CFGS:-pieces nopieces}
declare -A CFG=([pieces]="X=1" [nopieces]="SHARPLIGHT_NATIVE_MMQ_SK_PIECES=0")
for r in $(seq ${RUNS:-3}); do for c in $CFGS; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 16,33,48,64 --reps 20 --modes greedy --text > $O/${c}_decode_$r.txt 2>&1
  echo "$c $r: $(grep -E '^\| (16|33|48|64) ' $O/${c}_decode_$r.txt | awk -F'|' '{print $2":"$5}' | tr '\n' ' ')"
done; done
if [ -n "$PROFILE" ]; then for c in $CFGS; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 48,64 --reps 20 --modes greedy --text --profile 48,64 --profile-mode greedy --profile-top 60 > $O/${c}_decode_prof.txt 2>&1
done; fi
