#!/usr/bin/env bash
# #835: alternates SHARPLIGHT_GEMM_SCALED_COPY on / off (convnext-tiny b8, fast precision): timings and --profile tables into $OUT.
# usage: onoff.sh <tag> <rounds>   (run from the checkout; MODEL=, BATCH= to change)
cd "$(git rev-parse --show-toplevel)"
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
B=bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
export SHARPLIGHT_ONNX_MODELS=~/models/onnx ONNXBENCH_PROFILE_TOP=60
M=${MODEL:-$HOME/models/onnx/ref/zoo/convnext-tiny.json}
for r in $(seq 1 $2); do for mode in on off; do
  if [ $mode = off ]; then export SHARPLIGHT_GEMM_SCALED_COPY=0; else unset SHARPLIGHT_GEMM_SCALED_COPY; fi
  dotnet $B $M cuda --batch ${BATCH:-8} --fast-precision --runs 60 --budget-s 6 2>/dev/null | grep RESULT | python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r $mode gpuMin', r.get('gpuMinMs'), 'gpuMed', r.get('gpuMedMs'), 'rms', r.get('worstRms'))"
  mkdir -p ${OUT:-/tmp/ab835}; dotnet $B $M cuda --batch ${BATCH:-8} --fast-precision --runs 30 --budget-s 3 --profile 2>/dev/null | grep RESULT | python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print(r['profile'])" > ${OUT:-/tmp/ab835}/$1-$mode-$r.txt
done; done
