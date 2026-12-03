#!/usr/bin/env bash
# #835 A/B: a base build (origin/main worktree in ~/scratch/base835) vs this build, OnnxBench CUDA, fast and strict precision,
# alternated. usage: ab.sh <rounds>   (BATCHES="1 8" for more batches; models under ~/models/onnx)
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
NEW=$(git rev-parse --show-toplevel)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
BASE=$HOME/scratch/base835/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for r in $(seq 1 $1); do
for m in ref/zoo/convnext-tiny.json ref/vit-base-patch16-224.json; do
for b in ${BATCHES:-8}; do
for prec in fast strict; do
  P=; [ $prec = fast ] && P=--fast-precision
  for build in base new; do
    D=$BASE; [ $build = new ] && D=$NEW
    dotnet $D ~/models/onnx/$m cuda --batch $b $P --runs 60 --budget-s 6 2>/dev/null | grep RESULT | python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '$(basename $m .json)', 'b$b', '$prec', '$build', 'gpuMin', r.get('gpuMinMs'), 'gpuMed', r.get('gpuMedMs'), 'rms', r.get('worstRms'), 'ok', r.get('parityOk'))"
  done
done; done; done; done
