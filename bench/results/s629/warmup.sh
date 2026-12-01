#!/bin/bash
# #629: decode GPU ms of cold runs (GPU idle for 12 s before each) with and without the bench warm-up.
# warmup.sh MODEL LABEL [ROUNDS]; PROVIDER (default vulkan)
cd "$(dirname "$0")/../../.." || exit 1
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json} SHARPLIGHT_BENCH_STEPS=1
for round in $(seq "${3:-3}"); do
  for ms in 0 500 1000; do
    sleep 12
    out=$(SHARPLIGHT_BENCH_WARMUP_MS=$ms samples/Sharplight.Cli/bin/Release/net11.0/sharplight "$1" --provider "${PROVIDER:-vulkan}" --bench 512 --ctx 1024 2>&1)
    echo "$2 round $round warmup $ms: $(grep -o 'decode: best.*median [0-9.]*, wall' <<<"$out") | $(sed -n 's/decode GPU ms per step: //p' <<<"$out")"
  done
done
