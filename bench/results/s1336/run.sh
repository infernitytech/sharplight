#!/usr/bin/env bash
# #1336: prompt steps of a text-only batch on the token graph (text) vs the multimodal decode graph with a projector loaded (media),
# the media steps with two BatchBench builds: before = the whole embeddings input uploaded every step, after = only up to the last media row.
# Usage: run.sh <model.gguf> <mmproj.gguf> <before bin dir> <after bin dir> <out dir> [provider (default metal)] [rounds (default 3)]
# Build the "before" bin dir by replacing UploadEmbeddings' row count with `rows` in MultiSequenceDecoder.cs and copying
# bench/BatchBench/bin/Release/net11.0 after `dotnet build bench/BatchBench -c Release`.
set -euo pipefail
model=$1; mmproj=$2; before=$3; after=$4; out=$5; provider=${6:-metal}; rounds=${7:-3}
mkdir -p "$out"
common=(--slots 17 --ctx 4096 --batch 2560 --depth 256 --reps 20 --warmup 5 --modes greedy --mixed 0+512,0+2048)
for r in $(seq 1 "$rounds"); do
  order="text before after"; (( r % 2 == 0 )) && order="after before text"
  for cfg in $order; do
    case $cfg in
      text) dll=$after/BatchBench.dll; extra=() ;;
      before) dll=$before/BatchBench.dll; extra=(--mmproj "$mmproj" --media) ;;
      after) dll=$after/BatchBench.dll; extra=(--mmproj "$mmproj" --media) ;;
    esac
    f=$out/$provider.$cfg.r$r.txt
    echo "== $f"
    dotnet "$dll" "$model" --provider "$provider" "${common[@]}" ${extra[@]+"${extra[@]}"} > "$f" 2> "$f.err"
    grep '^| [0-9]* | [0-9]* (' "$f" || true
  done
done
