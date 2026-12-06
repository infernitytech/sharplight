#!/bin/bash
# usage: ab.sh <outdir> <engine> <model> <name:toggles>...
O=$1; ENG=$2; M=$3; shift 3
cd ~/.multiclaude/workspaces/sharplight~multi/slot-2/sharplight
for v in "$@"; do n=${v%%:*}; t=${v#*:}; [ "$t" = "$v" ] && t=""
  env $t SHARPLIGHT_VK_DEVICES=1 SHARPLIGHT_STEP_PROFILE=$O/$n.steps.csv OUT_DIR=$O PHASES=closed CONCS="4 16" CTX=3072 VLLM_VENV=$HOME/.venvs/vllm \
    bench/s1452/serve.sh $ENG $n $M
  gzip -f $O/$n.steps.csv $O/$n.server.log 2>/dev/null
done
echo ABDONE
