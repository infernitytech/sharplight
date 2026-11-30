#!/bin/bash
# usage: MAIN=<main's OnnxBench.dll> bitwise.sh <manifest.json>... [-- OnnxBench args]
# Runs each model on CUDA with this build and with MAIN, dumps the parity run's outputs (ONNXBENCH_DUMP_OUTPUTS) and compares them byte for byte.
export PATH=$HOME/.dotnet:$PATH SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
B=$(cd "$(dirname "$0")/../../.." && pwd)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
models=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do models+=("$1"); shift; done; [ "$1" = "--" ] && shift
out=$(mktemp -d)
for m in "${models[@]}"; do
  n=$(basename "$m" .json)
  for arm in main new; do
    dll=$B; [ $arm = main ] && dll=$MAIN
    ONNXBENCH_DUMP_OUTPUTS=$out/$n/$arm dotnet "$dll" "$m" cuda --runs 3 --budget-s 2 "$@" 2>&1 | grep -E "RESULT" | python3 -c "
import json,sys;l=sys.stdin.read();j=json.loads(l[l.index('{'):]);print('$n','$arm',j.get('parityOk'),'%.2e'%(j.get('worstRms') or 0),(j.get('error') or '')[:200])"
  done
  diff=0; for f in "$out/$n/main"/*; do cmp -s "$f" "$out/$n/new/$(basename "$f")" || { diff=1; echo "  DIFF $n $(basename "$f")"; }; done
  [ $diff = 0 ] && echo "  identical $n ($(ls "$out/$n/main" | wc -l) outputs)"
done
rm -rf "$out"
