#!/usr/bin/env bash
# #1328: Gemma 4 E4B Q4_K_M prompt / mixed steps with and without its projector, SHARPLIGHT_PRUNE_ROWS=0 vs default (§388).
# Usage: run.sh <model.gguf> <mmproj.gguf (E4B: the output of mmproj_vision_only.py)> <out dir> [providers (default "cuda vulkan")] [rounds (default 2)]
# Each round runs every (provider, config, toggle) once, configs and toggles rotated, so slow drift averages out.
set -euo pipefail
model=$1; mmproj=$2; out=$3; providers=${4:-cuda vulkan}; rounds=${5:-2}
here=$(cd "$(dirname "$0")/../../.." && pwd)
dll=$here/bench/BatchBench/bin/Release/net11.0/BatchBench.dll
mkdir -p "$out"
common=(--slots 17 --ctx 4096 --batch 2560 --depth 256 --reps 20 --warmup 5 --modes greedy --mixed 0+512,0+2048,8+512,16+2048)
for r in $(seq 1 "$rounds"); do
  for p in $providers; do
    for cfg in text mmproj media; do
      case $cfg in
        text) extra=() ;;
        mmproj) extra=(--mmproj "$mmproj") ;;
        media) extra=(--mmproj "$mmproj" --media) ;;
      esac
      order="1 0"; (( r % 2 == 0 )) && order="0 1"
      for prune in $order; do
        f=$out/$p.$cfg.prune$prune.r$r.txt
        echo "== $f"
        dotnet "$dll" "$model" --provider "$p" "${common[@]}" "${extra[@]}" --toggle SHARPLIGHT_PRUNE_ROWS=$prune > "$f" 2> "$f.err"
        grep '^| [0-9]* | [0-9]* (' "$f" || true
      done
    done
  done
done
