#!/bin/bash
# usage: [B=<OnnxBench.dll>] ab-vulkan.sh ROUNDS PROVIDER MANIFEST... [-- OnnxBench args]
# Alternates this build with and without SHARPLIGHT_NO_LAUNCH_BATCH=1 (order swapped every round); one line per run:
# provider, model, arm, round, stage, parity, worst rms, wall min, GPU-timestamp min, host load.
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
B=${B:-$(cd "$(dirname "$0")/../../.." && pwd)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
rounds=$1 prov=$2; shift 2
models=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do models+=("$1"); shift; done; [ "$1" = "--" ] && shift
for r in $(seq "$rounds"); do for m in "${models[@]}"; do
  arms="batch no-batch"; [ $((r % 2)) = 0 ] && arms="no-batch batch"
  for arm in $arms; do
    nb=; [ $arm = no-batch ] && nb=1
    SHARPLIGHT_NO_LAUNCH_BATCH=$nb dotnet "$B" "$m" "$prov" --runs 300 --budget-s 8 "$@" 2>&1 | grep -E "RESULT|rror" | python3 -c "
import json,sys
l=sys.stdin.read();j=json.loads(l[l.index('{'):])
print('$prov','$(basename "$m" .json)','$arm','r$r',j.get('stage'),j.get('parityOk'),'%.2e'%(j.get('worstRms') or 0),'wall',j.get('minMs'),'gpu',j.get('gpuMinMs'),'load','$(cut -d' ' -f1 /proc/loadavg)',(j.get('error') or '')[:200])"
  done
done; done
