#!/usr/bin/env bash
# #527 A/B: this branch's OnnxBench against another build's (main) on every survey manifest, CUDA, order swapped per model.
# Usage: ab.sh <main OnnxBench.dll> [manifest...]   (default: every ~/models/onnx/ref/survey/*.json)
# Prints one line per model and arm: parity, worst rms, gpuMin, minMs, concat launches per pass (from --profile).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
NEW=${NEW:-$HERE/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
OLD=$1; shift
DOTNET=${DOTNET:-$HOME/.dotnet/dotnet}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-$HOME/models/onnx} ONNXBENCH_PROFILE_TOP=400
manifests=("$@"); [ ${#manifests[@]} -eq 0 ] && manifests=($HOME/models/onnx/ref/survey/*.json)
one() {  # arm dll manifest
  timeout 1200 "$DOTNET" "$2" "$3" cuda --profile 2>/dev/null | grep '^RESULT' | tail -1 | cut -c8- | python3 "$HERE/parse.py" "$1" "$(basename "$3" .json)"
}
i=0
for m in "${manifests[@]}"; do
  if [ $((i % 2)) -eq 0 ]; then one main "$OLD" "$m"; one new "$NEW" "$m"; else one new "$NEW" "$m"; one main "$OLD" "$m"; fi
  i=$((i + 1))
done
