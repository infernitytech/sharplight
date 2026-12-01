#!/usr/bin/env bash
# usage: [PROVIDER=vulkan] [ENVS="- A=1 B=2"] ab.sh [rounds]  — yolov10n b1 on CUDA (or PROVIDER), fast and strict precision, topk_rows_sg (default) against topk_rows
# (SHARPLIGHT_NO_TOPK_SG_ROWS=1): wall / GPU minima, then one profiled run of each for the two TopK launches.
set -u
cd "$(dirname "$0")/../../.."
command -v dotnet >/dev/null || export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=${DLL:-bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
M=~/models/onnx/ref/yolov10n.json
for r in $(seq 1 ${1:-2}); do
  for prec in --fast-precision ""; do
    for e in ${ENVS:-- SHARPLIGHT_NO_TOPK_SG_ROWS=1}; do
      envs=(); [ "$e" != "-" ] && envs=("$e")
      env "${envs[@]}" dotnet $B $M ${PROVIDER:-cuda} $prec --batch 1 --runs 100 --budget-s 8 2>/dev/null | grep RESULT | \
        python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '${prec:-strict}', '$e', 'min', r.get('minMs'), 'med', r.get('medMs'), 'gpu', r.get('gpuMinMs'), 'rms', r.get('worstRms'))"
    done
  done
done
for prec in --fast-precision ""; do
  for e in ${ENVS:-- SHARPLIGHT_NO_TOPK_SG_ROWS=1}; do
    envs=(); [ "$e" != "-" ] && envs=("$e")
    echo "profile ${prec:-strict} $e"
    env "${envs[@]}" ONNXBENCH_PROFILE_TOP=400 dotnet $B $M ${PROVIDER:-cuda} $prec --batch 1 --runs 60 --budget-s 6 --profile 2>/dev/null | grep RESULT | \
      python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); p=r.get('profile',''); print(p.splitlines()[0]); [print(l) for l in p.splitlines() if 'topk' in l]"
  done
done
