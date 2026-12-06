#!/bin/bash
# usage: ab.sh <outdir> <model dir> <concs> <name:toggles>...   (toggles: space-separated K=V env)
O=$1; M=$2; C=$3; shift 3
cd ~/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight
for v in "$@"; do n=${v%%:*}; t=${v#*:}; [ "$t" = "$v" ] && t=""
  env $t SHARPLIGHT_STEP_PROFILE=$O/$n.steps.csv OUT_DIR=$O PHASES="${PHASES:-closed}" CONCS="$C" ${ENG_ARGS:-} bench/s1452/serve.sh ${ENG:-sharplight-cuda} $n $M ${EXTRA:-}
done
echo ABDONE
