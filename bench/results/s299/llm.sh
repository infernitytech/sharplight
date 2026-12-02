#!/bin/bash
# usage: NEW=<this build's Sharplight.Cli.dll> MAIN=<main's> [BENCH=512] [CTX=4096] llm.sh <gguf>...
# -> GPU ms per decode step of `--bench`, alternated main / this build / this build without the prefetch, 3 rounds per model
export PATH=$HOME/.dotnet:$PATH
for m in "$@"; do for r in 1 2 3; do
  for arm in main new off; do
    dll=$NEW; [ $arm = main ] && dll=$MAIN; e=; [ $arm = off ] && e="SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0"
    echo -n "$(basename "$m") $arm  "; env $e dotnet "$dll" "$m" --provider cuda --bench "${BENCH:-512}" --ctx "${CTX:-4096}" 2>&1 | grep -o "GPU ms/step: best [0-9.]*, median [0-9.]*"
  done; done; done
