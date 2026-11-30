#!/bin/bash
# Greedy 200-token CLI runs on the 27B Q8_0: plain (k = 0) and MTP k = 3, short / 636-token / chat prompts.
# EXTRA: more CLI options (--exact-q8 for the f32 form of Q8_0). Copied from s153.
# usage: ident.sh <out dir> <tag> [provider]   (env such as SHARPLIGHT_MMVQ_MAX_ROWS passes through)
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:?out dir}; TAG=${2:?tag}; PROV=${3:-vulkan}; mkdir -p "$OUT"
CLI=$HERE/../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
M=${MODEL:-$HOME/models/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf}  # the .slm has no MTP head
LONG="$(cat "$HERE/../../../docs/code-style.md")"
for K in 0 3; do
  "$CLI" "$M" --provider "$PROV" -n 200 --speculate-mtp $K ${EXTRA:-} -p "Write a short poem about the sea." > "$OUT/${TAG}_${PROV}_poem_k$K.txt" 2> "$OUT/${TAG}_${PROV}_poem_k$K.log"
  "$CLI" "$M" --provider "$PROV" -n 200 --speculate-mtp $K ${EXTRA:-} --ctx 4096 -p "$LONG" > "$OUT/${TAG}_${PROV}_long_k$K.txt" 2> "$OUT/${TAG}_${PROV}_long_k$K.log"
  "$CLI" "$M" --provider "$PROV" -n 200 --speculate-mtp $K ${EXTRA:-} --chat -p "Write a short poem about the sea." > "$OUT/${TAG}_${PROV}_chat_k$K.txt" 2> "$OUT/${TAG}_${PROV}_chat_k$K.log"
done
