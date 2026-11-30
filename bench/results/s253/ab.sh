#!/bin/bash
# usage: MAIN=<main's OnnxBench.dll> ab.sh [rounds]   -> alternated runs of main, this build, this build without launch batches
# (each line: arm, stage, parity, worst rms, wall min, GPU-timestamp min; see ../s231/run.sh)
here=$(cd "$(dirname "$0")" && pwd)
for r in $(seq 1 "${1:-3}"); do
  echo -n "main      "; B=$MAIN bash "$here/../s231/run.sh" | head -1
  echo -n "batch     "; bash "$here/../s231/run.sh" | head -1
  echo -n "no-batch  "; SHARPLIGHT_NO_LAUNCH_BATCH=1 bash "$here/../s231/run.sh" | head -1
done
