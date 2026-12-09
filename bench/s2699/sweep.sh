#!/usr/bin/env bash
# #2699: WebGPU prefill against the SIMT split target (SHARPLIGHT_CONCURRENT_WORKGROUPS; 0 = unknown, the 1,024 of a large GPU).
# usage: SHARPLIGHT_WEBGPU_LIBRARY=<libwgpu_native> bench/s2699/sweep.sh <model.gguf> [runs] > out.tsv
# Targets and prompt lengths: TARGETS="0 256 64", PROMPTS="128 256 384 448 512", BATCH=512. One line per run:
# model, target, prompt tokens, prefill tok/s (median of 5 inside the run). Runs alternate the targets.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
model=$1
runs=${2:-3}
cli="$root/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll"
for n in ${PROMPTS:-128 256 384 448 512}; do
  for ((r = 0; r < runs; r++)); do
    for target in ${TARGETS:-0 256 64}; do
      line=$(SHARPLIGHT_CONCURRENT_WORKGROUPS=$target python3 "$root/tools/gpu_lock.py" -- dotnet "$cli" "$model" \
        --provider webgpu --batch "${BATCH:-512}" --bench "$n" 2>&1 | grep -o 'prefill median of 5: [0-9.]* ms = [0-9.]* tok/s' || true)
      printf '%s\t%s\t%s\t%s\n' "$(basename "$model")" "$target" "$n" "$(echo "$line" | sed -E 's/.*= ([0-9.]+) tok.*/\1/')"
    done
  done
done
