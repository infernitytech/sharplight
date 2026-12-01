#!/usr/bin/env bash
# benchmarks §280 (#608): dumps one model's captured graphs (edges, streams, bytes, FLOPs) and per-launch times under the four arena rules of §275.
# Needs git apply bench/results/s608/instrument.patch and git apply --exclude=src/Sharplight.Cuda/CudaSegment.cs bench/results/s597/variants.patch on a
# build before #608 (6754fde4), then dotnet build bench/onnx/OnnxBench -c Release. usage: D=dir dump.sh model...
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
D=${D:-/tmp/s608}
for m in "$@"; do
 for arm in a271 main direct fallback; do
  case $arm in a271) e=SHARPLIGHT_ARENA_FRESH_ANCESTORS=0;; main) e=;; direct) e=SHARPLIGHT_ARENA_SETTLED_MODE=direct;; fallback) e=SHARPLIGHT_ARENA_SETTLED_MODE=direct,fallback;; esac
  rm -f $D/$m.$arm.order
  env $e SHARPLIGHT_TMP608_DUMP=$D/$m.$arm.order SHARPLIGHT_TMP608_TIMES=$D/$m.$arm.times dotnet $B ~/models/onnx/${REF:-ref/survey}/$m.json cuda --fast-precision --batch 1 --runs 10 --budget-s 1 --profile 2>&1 | grep RESULT | python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('$m','$arm', r.get('gpuMinMs'))"
 done
done
