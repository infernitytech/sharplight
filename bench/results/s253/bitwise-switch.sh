#!/bin/bash
# usage: bitwise-switch.sh PROVIDER MANIFEST... [-- OnnxBench args]
# Dumps the parity run's outputs (ONNXBENCH_DUMP_OUTPUTS) of this build with and without SHARPLIGHT_NO_LAUNCH_BATCH=1 and compares them byte
# for byte. A model with differing outputs is also run twice without batches, which tells whether it is deterministic at all.
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
B=${B:-$(cd "$(dirname "$0")/../../.." && pwd)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
prov=$1; shift
models=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do models+=("$1"); shift; done; [ "$1" = "--" ] && shift
out=$(mktemp -d)
run() { # model name, arm, NO_LAUNCH_BATCH value, args
  local m=$1 n=$2 arm=$3 nb=$4; shift 4
  SHARPLIGHT_NO_LAUNCH_BATCH=$nb ONNXBENCH_DUMP_OUTPUTS=$out/$n/$arm timeout 600 dotnet "$B" "$m" "$prov" --runs 3 --budget-s 2 "$@" 2>&1 | grep RESULT | python3 -c "
import json,sys;l=sys.stdin.read();j=json.loads(l[l.index('{'):]) if '{' in l else {'error':'no result'};print('$n','$arm',j.get('stage'),j.get('parityOk'),'%.2e'%(j.get('worstRms') or 0),(j.get('error') or '')[:200])"
}
same() { # model name, arm, arm
  local c=0; [ "$(ls "$out/$1/$2" 2>/dev/null | wc -l)" = "$(ls "$out/$1/$3" 2>/dev/null | wc -l)" ] || return 1
  for f in "$out/$1/$2"/*; do [ -f "$f" ] || return 1; cmp -s "$f" "$out/$1/$3/$(basename "$f")" || c=1; done; return $c
}
for m in "${models[@]}"; do
  n=$(basename "$m" .json)
  run "$m" "$n" batch "" "$@"; run "$m" "$n" no-batch 1 "$@"
  if same "$n" batch no-batch; then echo "  identical $n ($(ls "$out/$n/batch" | wc -l) outputs)"; else
    run "$m" "$n" no-batch2 1 "$@"
    if same "$n" no-batch no-batch2; then echo "  DIFF $n (no-batch runs agree)"; else echo "  DIFF $n (no-batch runs differ too, or no outputs)"; fi
  fi
  rm -rf "${out:?}/$n"
done
rm -rf "$out"
