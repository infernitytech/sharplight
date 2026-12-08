#!/bin/bash
# #2386: decode (16 / 48 / 64 rows, 256 deep) and 2,048-row prompt steps (8 x 256) of Qwen3-8B-AWQ rewritten as group 32
# (bench/results/s2361/awq_g128_to_g32.py), sharplight-server BatchBench built with -p:SharplightSource=local, per configuration:
# blocks (the defaults), windows (SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WBLK=0: the #2361 ring), stored (SHARPLIGHT_Q4Z_COMPACT=0). Round-robin, RUNS rounds.
# step.sh <model dir> <out dir>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BB="dotnet $ROOT/../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench.dll"
M=$1; O=$2; mkdir -p $O
declare -A CFG=([blocks]="X=1" [windows]="SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WBLK=0" [stored]="SHARPLIGHT_Q4Z_COMPACT=0")
for r in $(seq ${RUNS:-2}); do for c in blocks windows stored; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --reps 20 --modes logits > $O/${c}_decode_$r.txt 2>&1
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 > $O/${c}_prompt_$r.txt 2>&1
  echo "$c $r: $(grep -E '^\| (16|48|64) ' $O/${c}_decode_$r.txt | awk -F'|' '{print $2":"$5}' | tr '\n' ' ') prompt: $(grep -E '^\| 0 \| 2048' $O/${c}_prompt_$r.txt | awk -F'|' '{print $6}')"
done; done
# PROFILE=1: one profiled 16- and 64-row decode and 2,048-row prompt per configuration (per-launch means, --profile-top 40).
if [ -n "$PROFILE" ]; then for c in blocks windows stored; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --reps 10 --modes logits --profile 16,64 --profile-top 40 > $O/${c}_decode_prof.txt 2>&1
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 40 > $O/${c}_prompt_prof.txt 2>&1
done; fi
