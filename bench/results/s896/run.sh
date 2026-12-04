#!/bin/bash
# run.sh: #896 / benchmarks.md §307.1 — Llama-3.2-1B Q8_0, 32 / 64 sequences x 4096 keys, BatchBench arms default /
# SHARPLIGHT_ATTN_DECODE_ONE_RANGE=0 / SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1 (plus ARMS extras), ROUNDS alternating rounds.
# Usage: MODEL=<Llama-3.2-1B-Instruct-Q8_0.gguf> [ROUNDS=3] [ARMS="..."] run.sh > out.txt
cd "$(dirname "$0")/../../.." || exit 1
BB=bench/BatchBench/bin/Release/net11.0/BatchBench.dll
ARMS=${ARMS:-"default SHARPLIGHT_ATTN_DECODE_ONE_RANGE=0 SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1"}
for r in $(seq 1 "${ROUNDS:-3}"); do for a in $ARMS; do
  t=""; [ "$a" = default ] || t="--toggle $a"
  echo "round $r arm[$t]"
  dotnet "$BB" "$MODEL" --provider cuda --slots 64 --ctx 4608 --depth 4096 --sizes ${SIZES:-32,64} --modes greedy --reps 60 $t 2>&1 | grep '^| [0-9]'
done; done
