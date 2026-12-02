#!/bin/bash
# usage: MAIN=<main's OnnxBench.dll> ab.sh [rounds]   -> phi-3.5-mini q4f16 decode on CUDA, alternated: main, this build, this build
# without the weight prefetch (SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0); each line: stage, parity, worst rms, wall min, GPU-timestamp min
here=$(cd "$(dirname "$0")" && pwd)
for r in $(seq 1 "${1:-4}"); do
  echo -n "main  "; B=$MAIN bash "$here/../s231/run.sh" | head -1
  echo -n "pf    "; bash "$here/../s231/run.sh" | head -1
  echo -n "off   "; SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0 bash "$here/../s231/run.sh" | head -1
done
