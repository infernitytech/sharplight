#!/bin/bash
# #2404: Qwen3.8-27B-AWQ-INT4 decode steps on the RTX PRO 6000 (sharplight-server BatchBench built with -p:SharplightSource=local), per
# ring configuration, round-robin RUNS rounds: pairs (defaults: 2 / 4 stages, block slots), rxn3 (pairs on 3 / 4: MQN_RXN=3),
# windows (MQN_WBLK=0: #2361's pair ring), old (MQN_WPAIR=0: the 3 / 4 ring before #2361), stored (SHARPLIGHT_Q4Z_COMPACT=0: q4z_g32 blocks).
# nosk (MQN_SK=0): whole tiles where the lowering takes stream-K (the 27B gate / up at 33-64 rows on 188 SMs since #2404).
# PROFILE=1: one profiled 48- and 64-row decode per configuration (per-launch means, --profile-top 60), as bench/results/s1021/profile.sh.
# step.sh <model dir> <out dir>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BB="dotnet $ROOT/../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench.dll"
M=$1; O=$2; mkdir -p $O; CFGS=${CFGS:-pairs rxn3 windows old stored}
declare -A CFG=([pairs]="X=1" [rxn3]="SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RXN=3" [windows]="SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WBLK=0" [old]="SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WPAIR=0" [stored]="SHARPLIGHT_Q4Z_COMPACT=0" [nosk]="SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SK=0")
for r in $(seq ${RUNS:-2}); do for c in $CFGS; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 16,33,48,64 --reps 20 --modes greedy --text > $O/${c}_decode_$r.txt 2>&1
  echo "$c $r: $(grep -E '^\| (16|33|48|64) ' $O/${c}_decode_$r.txt | awk -F'|' '{print $2":"$5}' | tr '\n' ' ')"
done; done
if [ -n "$PROFILE" ]; then for c in $CFGS; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 48,64 --reps 20 --modes greedy --text --profile 48,64 --profile-mode greedy --profile-top 60 > $O/${c}_decode_prof.txt 2>&1
done; fi
