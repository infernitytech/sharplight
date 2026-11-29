#!/bin/bash
# §175 (#306): interleaved A/B of OnnxBench builds / switches on one model.
# usage: ab.sh <manifest> <batch> <runs> <cores> <threads> <rounds> <variant>...
#   variant = name:ENV=val[,ENV=val]; names starting with "base" run $BASE, the others $NEW (OnnxBench.dll of the two builds).
# prints: round name minMs medMs parityOk
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
M=$1; B=$2; N=$3; C=$4; T=$5; R=$6; shift 6
H=$(cd "$(dirname "$0")/../../onnx" && pwd)
NEW=${NEW:-$H/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the baseline build}
DOTNET=${DOTNET:-dotnet}
for r in $(seq 1 $R); do for v in "$@"; do
  name=${v%%:*}; rest=${v#*:}; dll=$NEW; [ "${name#base}" != "$name" ] && dll=$BASE
  o=$(env $(echo $rest | tr ',' ' ') SHARPLIGHT_CPU_THREADS=$T taskset -c $C $DOTNET $dll $SHARPLIGHT_ONNX_MODELS/ref/$M cpu --runs $N --batch $B 2>&1 | grep RESULT | tail -1 | cut -c8-)
  echo "$o" | python3 -c "import sys,json;j=json.load(sys.stdin);print('$r','$name',j['minMs'],j['medMs'],j['parityOk'])"
done; done
