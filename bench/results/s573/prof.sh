#!/usr/bin/env bash
# usage: [DLL=<other OnnxBench.dll>] [REF=ref/survey] prof.sh <model> <batch> <tag> -> bench/results/s573/profile-<model>-b<batch>-<tag>.txt
# (OnnxBench --profile, fast precision, CUDA; DLL defaults to this checkout's build); prints the stage rows.
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx ONNXBENCH_PROFILE_TOP=${TOP:-300}
out=bench/results/s573/profile-$1-b$2-$3.txt
dotnet ${DLL:-bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll} ~/models/onnx/${REF:-ref}/$1.json cuda --fast-precision --batch $2 --runs 60 --budget-s 6 --profile > $out 2>&1
python3 - "$out" <<'PY'
import json,sys
for l in open(sys.argv[1]):
    if l.startswith('RESULT'):
        r=json.loads(l[7:]); p=r.get('profile','').split('\n')
        print(sys.argv[1], r['stage'], 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', r.get('worstRms'), p[0])
        print('\n'.join(x for x in p[1:] if 'stage' in x or 'fused[Add] main' in x or 'resize' in x))
PY
