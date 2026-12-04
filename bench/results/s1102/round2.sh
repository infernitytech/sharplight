#!/bin/bash
# real-drive decode, interleaved rounds: automatic vs forced depth / ranks / gate off
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
M=${1:-~/models/gguf/DeepSeek-V3.1/DeepSeek-V3.1-Q4_K_M-00001-of-00009.gguf}
R=${2:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/ds/round2}; mkdir -p $R
base=(--provider cuda --cpu-offload --experts-on-disk --ctx 4096 --expert-cache 20G -p "The capital of France is" -n 64)
for round in 1 2; do
  for v in auto depth8 depth64 ranks8 ranks3 gate0 gate0_ranks3; do
    case $v in auto) e=();; depth8) e=(SHARPLIGHT_EXPERT_READ_DEPTH=8);; depth64) e=(SHARPLIGHT_EXPERT_READ_DEPTH=64);;
      ranks8) e=(SHARPLIGHT_EXPERT_PREDICT_RANKS=8);; ranks3) e=(SHARPLIGHT_EXPERT_PREDICT_RANKS=3);;
      gate0) e=(SHARPLIGHT_EXPERT_PREDICT_GATE=0);; gate0_ranks3) e=(SHARPLIGHT_EXPERT_PREDICT_GATE=0 SHARPLIGHT_EXPERT_PREDICT_RANKS=3);; esac
    log=$R/${v}_r$round.log
    echo "== $v r$round ${e[*]} load=$(cut -d' ' -f1 /proc/loadavg)" > $log
    env "${e[@]}" $CLI $M "${base[@]}" >> $log 2>&1; echo "rc=$?" >> $log
    grep -aE "^== |^prompt:|^experts on disk \(" $log | cut -c1-200
  done
done
echo ROUND2DONE
