#!/bin/bash
# usage: [B=<OnnxBench.dll>] run.sh [OnnxBench args]   -> stage, parity, worst rms, wall min, GPU-timestamp min (+ --profile table)
export PATH=$HOME/.dotnet:$PATH SHARPLIGHT_ONNX_MODELS=~/models/onnx
M=~/models/onnx/ref/survey/phi35-mini-q4f16.json; B=${B:-$(cd "$(dirname "$0")/../../.." && pwd)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
dotnet $B $M cuda --runs 300 --budget-s 8 "$@" 2>&1 | grep -E "RESULT|rror" | python3 -c "
import json,sys;l=sys.stdin.read();j=json.loads(l[l.index('{'):]);print(j.get('stage'),j.get('parityOk'),'%.2e'%(j.get('worstRms') or 0),'min',j.get('minMs'),'gpuMin',j.get('gpuMinMs'),(j.get('error') or '')[:300]); p=j.get('profile'); print(p[:1500] if p else '')"
