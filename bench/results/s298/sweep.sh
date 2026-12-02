#!/bin/bash
# usage: sweep.sh   -> phi-3.5-mini q4f16 GPU minimum per prefetch size (KiB) and block count (this build; the log also has the start after
# the batch launch, an earlier form of the rule)
here=$(cd "$(dirname "$0")" && pwd)
for r in 1 2; do
  echo -n "off          "; SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0 bash "$here/../s231/run.sh" | head -1
  for kib in 512 1024 2048 2600; do for bl in 1 2; do
    echo -n "kib$kib b$bl  "; SHARPLIGHT_CUDA_WEIGHT_PREFETCH=$kib SHARPLIGHT_CUDA_WEIGHT_PREFETCH_BLOCKS=$bl bash "$here/../s231/run.sh" | head -1
  done; done
done
