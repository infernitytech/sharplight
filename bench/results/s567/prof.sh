#!/usr/bin/env bash
# usage: prof.sh <model> <batch> <toggle value> -> bench/results/s567/profile-<model>-b<batch>-<value>.txt
# (OnnxBench --profile, fast precision, CUDA, SHARPLIGHT_CONV_CL_SCALED_CONCAT=<value>); prints the stage / concat rows.
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx ONNXBENCH_PROFILE_TOP=${TOP:-80}
out=bench/results/s567/profile-$1-b$2-$3.txt
SHARPLIGHT_CONV_CL_SCALED_CONCAT=$3 dotnet bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll ~/models/onnx/${REF:-ref}/$1.json cuda --fast-precision --batch $2 --runs 60 --budget-s 6 --profile > $out 2>&1
python3 - "$out" <<'PY'
import json,sys
for l in open(sys.argv[1]):
    if l.startswith('RESULT'):
        r=json.loads(l[7:]); p=r.get('profile','').split('\n')
        print(sys.argv[1], r['stage'], 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', r.get('worstRms'), p[0])
        print('\n'.join(x for x in p[1:] if 'stage' in x or 'concat' in x))
PY
