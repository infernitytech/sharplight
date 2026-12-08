#!/bin/bash
# #2236 Metal matrix on the Mac mini M6 (16 GB): Sharplight against mlx-lm (same MLX safetensors) and llama.cpp (same GGUF) for
# Gemma 4 E4B and Qwen3-1.7B / 4B / 8B at 4 and 8 bits.
#
# usage: bench/s2236/run.sh            (no arguments; everything through the variables below)
#
# Protocol: bench/s1251_matrix.sh's (docs/benchmarks.md §364), with the issue's points: ppN = prefill of N random tokens from an
# empty cache at BATCH (2048) rows per pass for N in PP (512 4096 16384); tgN = 64 decode steps at depth N for N in TG (0 4096 16384;
# depth 0 = a 1-token prompt for Sharplight and mlx-lm, -d 0 for llama-bench). All layers on the GPU, f16 KV, one sequence, greedy,
# REPS (3) timed runs per point and engine.
# Per checkpoint of models.tsv (manifest order, one on disk at a time): download, PASSES (2) passes of every engine back to back (so
# all engines of a checkpoint run within the same hour), then the quality gate (wikitext-2 PPL as llama-perplexity -c 2048 --chunks 4
# computes it: bench/PplBench for Sharplight, mlx_bench.py --ppl for mlx-lm, llama-perplexity for llama.cpp; plus a greedy chat answer
# of Sharplight), then the checkpoint is deleted (DELETE_AFTER=1).
# Every engine run goes through mem_guard.py (memory pressure, swap, wired peak -> mem.tsv; kills a run past WIRED_LIMIT_MB) and
# tools/gpu_lock.py (the machine-wide GPU lock, one hold per engine run).
#
# env: MODELS (all of models.tsv), ROWS, ENGINES (sharplight-metal mlx-metal llama-metal), PP, TG, REPS, BATCH, PASSES (2; 0 = the
#      quality gate only),
#      MODELS_DIR (~/models/s2236), OUT_DIR (bench/results/s2236/<host>), DELETE_AFTER (1), QUALITY (1), LLAMA_DIR (folder with
#      llama-bench / llama-perplexity; ~/src/llama.cpp-b12774/build/bin), MLX_VENV (~/.venvs/vllm-metal: mlx-lm), SHARPLIGHT_CLI,
#      SL_BF16_LIMIT_GB (10: Sharplight decodes 8-bit MLX weights to BF16, twice the file; larger ones are recorded as n/a
#      instead of being loaded on the 16 GB machine), WIKITEXT, DRY_RUN.
# Output: OUT_DIR/pass<k>/ with sharplight-metal_<name>.txt (+ _<N>.err logs), llama-metal_<name>.jsonl / .log,
# mlx-metal_<name>.json / .log, status.tsv, mem.tsv; OUT_DIR/quality.tsv, ppl_*.log, chat_*.txt, checkpoints.tsv.
# Report: python3 bench/s2236/report.py
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$BENCH/.." && pwd)"
HOST=$(hostname -s 2>/dev/null || hostname)
OUT_DIR=${OUT_DIR:-$BENCH/results/s2236/$HOST}; mkdir -p "$OUT_DIR"
MODELS_DIR=${MODELS_DIR:-$HOME/models/s2236}
MODELS=${MODELS:-}; ROWS=${ROWS:-}; ENGINES=${ENGINES:-sharplight-metal mlx-metal llama-metal}
PP=${PP:-512 4096 16384}; TG=${TG:-0 4096 16384}; REPS=${REPS:-3}; BATCH=${BATCH:-2048}; PASSES=${PASSES:-2}
LLAMA_DIR=${LLAMA_DIR:-$HOME/src/llama.cpp-b12774/build/bin}
MLX_VENV=${MLX_VENV:-$HOME/.venvs/vllm-metal}
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
PPL=$BENCH/PplBench/bin/Release/net11.0/PplBench
WIKI=${WIKITEXT:-$MODELS_DIR/wikitext/wikitext-2-raw/wiki.test.raw}
PROMPT="Explain in two sentences why the sky is blue."
# As bench/s1292/run.sh on Metal (#1294, #1307): no prefault lock and copied weights, so a file's pages stay evictable page cache.
export SHARPLIGHT_MTL_PREFAULT_LOCK=${SHARPLIGHT_MTL_PREFAULT_LOCK:-0} SHARPLIGHT_MTL_NO_COPY=${SHARPLIGHT_MTL_NO_COPY:-0}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi

has() { case " $1 " in *" $2 "*) return 0 ;; esac; return 1; }
record() {  # record <file> <key1> <key2> <fields...>: replaces the line of the two keys
  local file=$1 a=$2 b=$3; shift 3
  touch "$file"
  awk -F'\t' -v a="$a" -v b="$b" '!($1 == a && $2 == b)' "$file" > "$file.tmp"
  printf '%s\t%s' "$a" "$b" >> "$file.tmp"; printf '\t%s' "$@" >> "$file.tmp"; echo >> "$file.tmp"
  mv "$file.tmp" "$file"
}
# guarded <label> <mem.tsv> <command...>: under the GPU lock and the memory guard.
guarded() {
  local label=$1 mem=$2; shift 2
  python3 "$ROOT/tools/gpu_lock.py" -- python3 "$HERE/mem_guard.py" "$label" "$mem" -- "$@"
}
first_error() {
  grep -h -v -E 'WARNING|Traceback' "$@" 2> /dev/null | grep -E -i -m1 'error|exception|not supported|unsupported|out of memory|does not fit|no room|failed|killed' \
    | cut -c1-200 | tr '\t' ' '
}
sizes=$(echo $PP $TG | tr ' ' '\n' | sort -n -u | tr '\n' ' ')

bench_engine() {  # bench_engine <engine> <name> <model path> <pass dir>; echoes "<points> <wanted>"
  local eng=$1 name=$2 mp=$3 dir=$4 n=0 want=0 N
  want=$(($(echo $PP | wc -w) + $(echo $TG | wc -w)))
  case $eng in
    sharplight-metal)
      local out=$dir/${eng}_$name.txt; : > "$out"
      echo "# $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) sharplight --provider metal --batch $BATCH (loadavg $(sysctl -n vm.loadavg))" >> "$out"
      for N in $sizes; do
        local bn=$N; [ "$N" = 0 ] && bn=1   # depth 0: a 1-token prompt
        SHARPLIGHT_BENCH_DECODE_RUNS=$REPS SHARPLIGHT_BENCH_PREFILL_REPEATS=$((REPS - 1)) guarded "$name $eng $N" "$dir/mem.tsv" \
          "$CLI" "$mp" --provider metal --bench "$bn" --ctx $((bn + 128)) --batch "$BATCH" 2> "$dir/${eng}_${name}_$N.err" \
          | grep -E '^prefill' | sed "s/^/[N=$N] /" >> "$out"
      done
      n=$(python3 - "$out" "$PP" "$TG" <<'EOF'
import re, sys
got = {int(m.group(1)) for m in (re.match(r"\[N=(\d+)\] prefill .*per run", l) for l in open(sys.argv[1])) if m}
print(sum(int(x) in got for x in sys.argv[2].split()) + sum(int(x) in got for x in sys.argv[3].split()))
EOF
) ;;
    llama-metal)
      local out=$dir/${eng}_$name.jsonl log=$dir/${eng}_$name.log; : > "$out"
      echo "loadavg: $(sysctl -n vm.loadavg)" > "$log"
      local lb=("$LLAMA_DIR/llama-bench" -m "$mp" -ngl 99 -fa 1 -b "$BATCH" -ub "$BATCH" -r "$REPS" -o jsonl)
      for N in $PP; do
        DYLD_LIBRARY_PATH="$LLAMA_DIR" guarded "$name $eng pp$N" "$dir/mem.tsv" "${lb[@]}" -p "$N" -n 0 >> "$out" 2>> "$log"
      done
      for N in $TG; do
        DYLD_LIBRARY_PATH="$LLAMA_DIR" guarded "$name $eng tg$N" "$dir/mem.tsv" "${lb[@]}" -p 0 -n 64 -d "$N" >> "$out" 2>> "$log"
      done
      n=$(grep -c '"avg_ts"' "$out") ;;
    mlx-metal)
      local out=$dir/${eng}_$name.json log=$dir/${eng}_$name.log; rm -f "$out"
      echo "loadavg: $(sysctl -n vm.loadavg)" > "$log"
      guarded "$name $eng" "$dir/mem.tsv" "$MLX_VENV/bin/python" -I "$HERE/mlx_bench.py" "$mp" "$name" --pp "$(echo $PP | tr ' ' ,)" \
        --tg "$(echo $TG | tr ' ' ,)" --reps "$REPS" --batch "$BATCH" --out "$out" >> "$log" 2>&1
      # a run that died keeps the points it printed
      [ -f "$out" ] || python3 - "$log" "$out" "$name" <<'EOF'
import json, sys
res = {}
for l in open(sys.argv[1]):
    if l.startswith('{"'):
        res.update(json.loads(l))
if res:
    json.dump({"name": sys.argv[3], "engine": "mlx-lm", "partial": True, "results": res}, open(sys.argv[2], "w"))
EOF
      n=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['results']))" "$out" 2> /dev/null || echo 0) ;;
  esac
  echo "${n:-0} $want"
}

quality() {  # quality <engine> <name> <model path>
  local eng=$1 name=$2 mp=$3 v log=$OUT_DIR/ppl_${1}_$2.log
  case $eng in
    sharplight-metal)
      guarded "$name $eng ppl" "$OUT_DIR/mem-quality.tsv" "$PPL" "$mp" --text "$WIKI" --provider metal --seq 2048 --chunk 2048 --tokens 8192 \
        --score-from 1024 --bos auto > "$log" 2>&1 < /dev/null
      v=$(grep -E 'predictions, mean NLL' "$log" | grep -oE 'PPL [0-9.]+' | grep -oE '[0-9.]+$')
      if [ -z "$v" ]; then
        # Gemma (262,144 tokens): 2,048 logits rows overflow InferenceSession's byte count (OverflowException); 1,024-row steps fit.
        guarded "$name $eng ppl-1024" "$OUT_DIR/mem-quality.tsv" "$PPL" "$mp" --text "$WIKI" --provider metal --seq 2048 --chunk 1024 \
          --tokens 8192 --score-from 1024 --bos auto > "$log" 2>&1 < /dev/null
        v=$(grep -E 'predictions, mean NLL' "$log" | grep -oE 'PPL [0-9.]+' | grep -oE '[0-9.]+$')
      fi
      guarded "$name $eng chat" "$OUT_DIR/mem-quality.tsv" "$CLI" "$mp" --provider metal --chat -n 48 --ctx 1024 -p "$PROMPT" \
        > "$OUT_DIR/chat_metal_$name.txt" 2> /dev/null < /dev/null ;;
    mlx-metal)
      guarded "$name $eng ppl" "$OUT_DIR/mem-quality.tsv" "$MLX_VENV/bin/python" -I "$HERE/mlx_bench.py" "$mp" "$name" --ppl "$WIKI" > "$log" 2>&1
      v=$(grep -oE '"ppl": [0-9.]+' "$log" | tail -1 | grep -oE '[0-9.]+$') ;;
    llama-metal)
      DYLD_LIBRARY_PATH="$LLAMA_DIR" guarded "$name $eng ppl" "$OUT_DIR/mem-quality.tsv" "$LLAMA_DIR/llama-perplexity" -m "$mp" -ngl 99 -fa on \
        -c 2048 -b 2048 -ub 2048 --chunks 4 -f "$WIKI" > "$log" 2>&1 < /dev/null
      v=$(grep -m1 -oE 'Final estimate: PPL = [0-9.]+' "$log" | grep -oE '[0-9.]+$') ;;
  esac
  record "$OUT_DIR/quality.tsv" "$name" "$eng" "${v:-fail}"; echo "   quality $eng $name PPL ${v:-fail}"
}

if [ "${DRY_RUN:-0}" != 1 ]; then
  [ -x "$CLI" ] || nice -n 10 dotnet build "$ROOT/samples/Sharplight.Cli" -c Release -v q > /dev/null || exit 1
  [ -x "$PPL" ] || nice -n 10 dotnet build "$BENCH/PplBench" -c Release -v q > /dev/null || exit 1
  [ "${QUALITY:-1}" != 1 ] || [ -f "$WIKI" ] || { echo "missing $WIKI (wikitext-2-raw's wiki.test.raw)"; exit 1; }
fi

grep -v '^#' "$HERE/models.tsv" | while IFS=$'\t' read -r model family row format repo file engines; do
  [ -n "$model" ] || continue
  [ -z "$MODELS" ] || has "$MODELS" "$model" || continue
  [ -z "$ROWS" ] || has "$ROWS" "$row" || continue
  name=$model-$row
  plan=()
  has "${engines//,/ }" sl && has "$ENGINES" sharplight-metal && plan+=(sharplight-metal)
  has "${engines//,/ }" mlx && has "$ENGINES" mlx-metal && plan+=(mlx-metal)
  has "${engines//,/ }" llama && has "$ENGINES" llama-metal && plan+=(llama-metal)
  [ ${#plan[@]} -gt 0 ] || continue
  dest=$MODELS_DIR/${repo#*/}
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "plan: ${plan[*]} $name ($repo ${file/#-/}) pp: $PP tg: $TG x $PASSES passes"; continue; fi
  echo "== $name: $(date '+%F %T'), free disk $(df -g / | awk 'NR == 2 { print $4 }') GB, swap $(sysctl -n vm.swapusage)"
  mp=$(python3 -I "$BENCH/s1292/fetch.py" "$repo" "$file" "$dest" < /dev/null) || {
    for eng in "${plan[@]}"; do for p in $(seq "$PASSES"); do mkdir -p "$OUT_DIR/pass$p"; record "$OUT_DIR/pass$p/status.tsv" "$name" "$eng" fail 0 "download of $repo failed"; done; done
    continue; }
  gb=$(du -skL "$mp" | awk '{ printf "%.1f", $1 / 1048576 }')
  skip_sl=""
  if [ "$format" = mlx ] && [ "$family" = 8bit ] && awk -v g="$gb" -v l="${SL_BF16_LIMIT_GB:-10}" 'BEGIN { exit !(2 * g > l) }'; then
    skip_sl="8-bit MLX weights decode to BF16 in Sharplight: $(awk -v g="$gb" 'BEGIN { printf "%.1f", 2 * g }') GB does not fit 16 GB"
  fi
  for p in $([ "$PASSES" -gt 0 ] && seq "$PASSES"); do
    dir=$OUT_DIR/pass$p; mkdir -p "$dir"
    for eng in "${plan[@]}"; do
      record "$OUT_DIR/checkpoints.tsv" "$name" "$eng" "$repo" "$file" "$gb"
      if [ "$eng" = sharplight-metal ] && [ -n "$skip_sl" ]; then record "$dir/status.tsv" "$name" "$eng" n/a 0 "$skip_sl"; continue; fi
      echo "   pass $p $eng $name ($(date +%T))"
      set -- $(bench_engine "$eng" "$name" "$mp" "$dir" < /dev/null)
      n=$1; want=$2
      if [ "$n" -ge "$want" ]; then st=ok; elif [ "$n" -gt 0 ]; then st=partial; else st=fail; fi
      note=""; [ "$st" = ok ] || note=$(first_error "$dir/${eng}_${name}"*.err "$dir/${eng}_$name.log")
      record "$dir/status.tsv" "$name" "$eng" "$st" "$n/$want" "${note:-}"
      echo "      -> $st ($n/$want points) ${note:-}"
    done
  done
  if [ "${QUALITY:-1}" = 1 ]; then
    for eng in "${plan[@]}"; do
      if [ "$eng" = sharplight-metal ] && [ -n "$skip_sl" ]; then continue; fi
      quality "$eng" "$name" "$mp" < /dev/null
    done
  fi
  if [ "${DELETE_AFTER:-1}" = 1 ]; then
    if [ "$file" = - ]; then rm -rf "$dest"; else rm -f "$dest/$file"; rmdir "$dest" 2> /dev/null; fi
  fi
done
echo "done: $(date '+%F %T'); report: python3 bench/s2236/report.py"
