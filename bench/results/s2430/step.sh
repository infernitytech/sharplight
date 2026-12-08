#!/bin/bash
# #2430: 16 / 48 / 64-row decode steps (256 deep) of Qwen3-8B-AWQ rewritten as group 32 (bench/results/s2361/awq_g128_to_g32.py),
# sharplight-server BatchBench built with -p:SharplightSource=local, per configuration: compact (the defaults: q4z_g32c with
# superblock-pair copies), single (SHARPLIGHT_NATIVE_KQ_PAIRS=0: q4z_g32c as on main, which had no pair form for it; stored
# matrices lose theirs too), stored (SHARPLIGHT_Q4Z_COMPACT=0: Q4Z_G32 blocks with pairs). Round-robin, RUNS rounds, then one
# profiled 16- and 64-row decode per configuration (per-launch means, --profile-top 40).
# step.sh <model dir> <out dir>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BB="dotnet $ROOT/../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench.dll"
M=$1; O=$2; mkdir -p $O
declare -A CFG=([compact]="X=1" [single]="SHARPLIGHT_NATIVE_KQ_PAIRS=0" [stored]="SHARPLIGHT_Q4Z_COMPACT=0")
for r in $(seq ${RUNS:-2}); do for c in compact single stored; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --reps 20 --modes logits > $O/${c}_decode_$r.txt 2>&1
  echo "$c $r: $(grep -E '^\| (16|48|64) ' $O/${c}_decode_$r.txt | awk -F'|' '{print $2":"$5}' | tr '\n' ' ')"
done; done
for c in compact single stored; do
  env ${CFG[$c]} $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --reps 10 --modes logits --profile 16,64 --profile-top 40 > $O/${c}_decode_prof.txt 2>&1
done
