#!/bin/bash
# usage: ab_roots.sh <manifest> <provider> <rounds> <label=checkout> [<label=checkout> ...]   -> ab.sh's line per checkout, alternated per round
# The checkouts need a Release build of bench/onnx/OnnxBench; `dotnet` is the one on PATH (net11.0). Pin the GPU with SHARPLIGHT_VK_DEVICES.
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
m=$1; p=$2; r=$3; shift 3
for i in $(seq $r); do for e in "$@"; do
dotnet ${e#*=}/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll $m $p --runs 300 --budget-s 8 $EXTRA 2>&1 | python3 -c "
import json,sys;l=sys.stdin.read();j=json.loads(l[l.index('{'):])
print('${e%%=*}', j.get('stage'), j.get('parityOk'), 'worstRms=%.2e'%(j.get('worstRms') or 0), 'min=%s med=%s gpuMin=%s gpuMed=%s'%(j.get('minMs'),j.get('medMs'),j.get('gpuMinMs'),j.get('gpuMedMs')), j.get('error') or '')"
done; done
