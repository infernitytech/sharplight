#!/bin/bash
# A/B of #1802: DynamicInt8MatMulOp's tile scaling per 32 values (SHARPLIGHT_CPU_INT8_WHOLE_CHUNK=0) vs once per 512-value chunk,
# interleaved; int8 ViTs on 32 cores. Usage: ab.sh <OnnxBench.dll> <batch>...  (MODEL=vit-b16-int8-qdq by default)
cd "$(dirname "$0")"
f=$1; shift
export SHARPLIGHT_ONNX_MODELS=~/models/onnx DOTNET_ROOT=~/.dotnet DOTNET_PROCESSOR_COUNT=32
for b in "$@"; do for pass in 1 2; do
  for mode in old new; do
    if [ $mode = old ]; then t="--toggle SHARPLIGHT_CPU_INT8_WHOLE_CHUNK=0"; else t=""; fi
    r=$(taskset -c 0-31 nice -n 10 ~/.dotnet/dotnet $f ~/models/onnx/s1491/ref/${MODEL:-vit-b16-int8-qdq}.json cpu --batch $b --runs ${RUNS:-30} --min-runs ${MINRUNS:-10} --budget-s ${BUDGET:-15} $t 2>&1 | grep RESULT)
    echo "b=$b pass=$pass $mode $(echo "$r" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()[7:]); print("min %.1f med %.1f rms %.4f runs %d"%(d["minMs"],d["medMs"],d["worstRms"],d["runs"]))')"
  done
done; done
