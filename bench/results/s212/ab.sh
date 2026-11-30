#!/bin/bash
# usage: ab.sh <manifest> <provider> <rounds> [extra args]   -> gpuMin / min per engine per round (base = origin/main build in $BASE_ROOT)
export PATH=$HOME/.dotnet:$PATH SHARPLIGHT_ONNX_MODELS=~/models/onnx
m=$1; p=$2; r=$3; shift 3
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
NEW=$ROOT/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
BASE=${BASE_ROOT:-/tmp/sl71-base}/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for i in $(seq $r); do for e in base new; do d=$BASE; [ $e = new ] && d=$NEW
dotnet $d $m $p --runs 300 --budget-s 8 "$@" 2>&1 | python3 -c "
import json,sys;l=sys.stdin.read();j=json.loads(l[l.index('{'):])
print('$e', j.get('stage'), j.get('parityOk'), 'worstRms=%.2e'%(j.get('worstRms') or 0), 'min=%s med=%s gpuMin=%s gpuMed=%s'%(j.get('minMs'),j.get('medMs'),j.get('gpuMinMs'),j.get('gpuMedMs')), j.get('error') or '')"
done; done
