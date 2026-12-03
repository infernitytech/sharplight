#!/bin/bash
# #1292 quality gate (#1293, §364 style): a speed number counts only if the engine computes the same thing.
#   - every Sharplight row (GGUF and safetensors): wikitext-2 PPL through the prompt path, bench/PplBench --score-from 1024
#     (4 x 2,048 tokens, 2,048-row steps, the second half of each window scored and BOS first where the vocabulary adds one, as
#     llama-perplexity does), per backend;
#   - GGUF rows with llama.cpp: llama-perplexity -c 2048 -b 2048 -ub 2048 --chunks 4 -fa on on the same file, per backend;
#   - every Sharplight row: a greedy chat answer (--chat, 48 tokens) as a coherence check, mainly for the safetensors rows that have no
#     same-file PPL reference.
# usage: bench/s1292/quality.sh <backend...>     (cuda | vulkan)
# env: like run.sh (MODELS, ROWS, MODELS_DIR, OUT_DIR, LLAMA_DIR, LLAMA_BUILD, LLAMA_CUDA, SHARPLIGHT_VK_DEVICES), WIKITEXT
#      (wiki.test.raw of wikitext-2-raw; default $MODELS_DIR/wikitext/wikitext-2-raw/wiki.test.raw).
# Output in OUT_DIR: quality.tsv (name, engine, backend, ppl or "fail"), ppl_<engine>-<backend>_<name>.log, chat_<backend>_<name>.txt.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(cd "$HERE/.." && pwd)"
HOST=$(hostname -s 2>/dev/null || hostname)
OUT_DIR=${OUT_DIR:-$BENCH/results/s1292/$HOST}; mkdir -p "$OUT_DIR"
MODELS_DIR=${MODELS_DIR:-$HOME/models/s1292}
MODELS=${MODELS:-qwen27b e4b}; ROWS=${ROWS:-}
WIKI=${WIKITEXT:-$MODELS_DIR/wikitext/wikitext-2-raw/wiki.test.raw}
CLI=${SHARPLIGHT_CLI:-$BENCH/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
PPL=$BENCH/PplBench/bin/Release/net11.0/PplBench
[ $# -gt 0 ] || { sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 1; }
[ -f "$WIKI" ] || { echo "missing $WIKI"; exit 1; }
[ -x "$PPL" ] || nice -n 10 dotnet build "$BENCH/PplBench" -c Release -v q > /dev/null || exit 1
Q=$OUT_DIR/quality.tsv; touch "$Q"
PROMPT="Explain in two sentences why the sky is blue."

has() { case " $1 " in *" $2 "*) return 0 ;; esac; return 1; }
record() {
  awk -F'\t' -v n="$1" -v e="$2" -v b="$3" '!($1 == n && $2 == e && $3 == b)' "$Q" > "$Q.tmp"
  printf '%s\t%s\t%s\t%s\n' "$@" >> "$Q.tmp"; mv "$Q.tmp" "$Q"
}

grep -v '^#' "$HERE/models.tsv" | while IFS=$'\t' read -r model family row format repo file engines; do
  [ -n "$model" ] && [ "$format" != mlx ] || continue
  has "$MODELS" "$model" || continue
  [ -z "$ROWS" ] || has "$ROWS" "$row" || continue
  name=$model-$row
  dest=$MODELS_DIR/${repo#*/}
  mp=$dest; [ "$file" = - ] || mp=$dest/$file
  [ -e "$mp" ] || { echo "skip $name: $mp missing (run.sh downloads it)"; continue; }
  for b in "$@"; do
    if has "${engines//,/ }" sl; then
      log=$OUT_DIR/ppl_sharplight-${b}_$name.log
      "$PPL" "$mp" --text "$WIKI" --provider "$b" --seq 2048 --chunk 2048 --tokens 8192 --score-from 1024 --bos auto > "$log" 2>&1 < /dev/null
      v=$(grep -E 'predictions, mean NLL' "$log" | grep -oE 'PPL [0-9.]+' | grep -oE '[0-9.]+$')
      record "$name" sharplight "$b" "${v:-fail}"; echo "$name sharplight-$b PPL ${v:-fail}"
      "$CLI" "$mp" --provider "$b" --chat -n 48 --ctx 1024 -p "$PROMPT" > "$OUT_DIR/chat_${b}_$name.txt" 2> /dev/null < /dev/null
    fi
    if has "${engines//,/ }" llama && [ "$format" = gguf ]; then
      lb=$b; [ "$b" = cuda ] && lb=${LLAMA_CUDA:-cuda12}
      L=${LLAMA_DIR:?set LLAMA_DIR}/runtime.llama-${LLAMA_BUILD:-b12948}-$lb
      log=$OUT_DIR/ppl_llama-${b}_$name.log
      LD_LIBRARY_PATH="$L" "$L/llama-perplexity" -m "$mp" -ngl 99 -fa on -c 2048 -b 2048 -ub 2048 --chunks 4 -f "$WIKI" > "$log" 2>&1 < /dev/null
      v=$(grep -m1 -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.]+' "$log" | sed 's/Final estimate: PPL = //')
      record "$name" llama.cpp "$b" "${v:-fail}"; echo "$name llama-$b PPL ${v:-fail}"
    fi
  done
done
