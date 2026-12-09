#!/bin/bash
# #2485: Qwen3-8B-AWQ decode steps on the RTX 4090 (sharplight-server BatchBench built with -p:SharplightSource=local), stream-K where the
# lowering takes it (sk: gate / up, 192 tiles on 128 SMs, where it runs on the int8 GEMM) against whole tiles (nosk: MQN_SK=0), round-robin RUNS rounds.
# SIZES (16,33,48,64; Q4Z_G128 takes the int8 GEMM from 65 rows on GeForce Ada, so 72,80,96,128 with SLOTS=128 is where stream-K runs),
# PROFILE=1 with PSIZES (48,64): profiled decodes per configuration (per-launch means). step.sh <model dir> <out dir>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BB="dotnet $ROOT/../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench.dll"
M=$1; O=$2; mkdir -p $O; CFGS=${CFGS:-sk nosk}
declare -A CFG=([sk]="X=1" [nosk]="SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SK=0")
for r in $(seq ${RUNS:-3}); do for c in $CFGS; do
  env ${CFG[$c]} $BB $M --provider cuda --slots ${SLOTS:-64} --ctx 512 --depth 256 --sizes ${SIZES:-16,33,48,64} --reps 20 --modes greedy --text > $O/${c}_decode_$r.txt 2>&1
  echo "$c $r: $(grep -E "^\\| [0-9]+ " $O/${c}_decode_$r.txt | awk -F'|' '{print $2":"$5}' | tr '\n' ' ')"
done; done
if [ -n "$PROFILE" ]; then for c in $CFGS; do
  env ${CFG[$c]} $BB $M --provider cuda --slots ${SLOTS:-64} --ctx 512 --depth 256 --sizes ${PSIZES:-48,64} --reps 20 --modes greedy --text --profile ${PSIZES:-48,64} --profile-mode greedy --profile-top 60 > $O/${c}_decode_prof.txt 2>&1
done; fi
