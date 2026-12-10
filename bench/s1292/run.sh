#!/bin/bash
# #1292 benchmark matrix: Qwen3.8-27B (dense) and Gemma 4 E4B (Qwen4-35B-A3B, MoE, since #2330: MODELS=qwen4) at 4-bit, 8-bit and NVFP4, on every backend of this host, Sharplight
# against llama.cpp and vLLM, at several context sizes. One host runs its backends; bench/s1292/table.py merges the hosts.
#
# usage: bench/s1292/run.sh <backend...>        backend: cuda | vulkan | metal
#   e.g. fedora-blackwell: bench/s1292/run.sh cuda vulkan        Mac mini: MODELS=e4b bench/s1292/run.sh metal
#
# Every point goes through bench/s1251_matrix.sh, so the protocol is §364's (#1251): ppN = prefill of N random tokens from an
# empty cache at BATCH (2048) rows per pass, tgN = 64 decode steps at depth N, all layers on the GPU, flash attention, f16 KV
# for GGUFs (vLLM: "auto"), one sequence, no speculation, no prefix cache.
#
# Checkpoints come from bench/s1292/models.tsv (one line per checkpoint and the engines that load it). Per backend the engines
# are: sharplight-<backend> (rows with "sl", not mlx), llama-<backend> (GGUF rows with "llama"), vllm (CUDA, hf rows),
# vllm-metal (metal, mlx rows). vLLM has no Vulkan backend: those cells are recorded as n/a.
#
# env: MODELS ("qwen27b e4b"; "qwen4" is not in the default set), ROWS (all rows; e.g. "q4_k_m fp8"), ENGINES (all; e.g. "sharplight-cuda vllm"),
#      CTXS (default "512 4096 16384 32768"; CTXS_<model> overrides it per model, e.g. CTXS_qwen27b="512 4096 16384"; the entry
#      "max" is the checkpoint's largest prompt, its trained context minus the 128 tokens s1251_matrix.sh adds for decoding,
#      resolved by bench/s1292/max_ctx.py after the download, #2825: CTXS="4096 max" ENGINES="sharplight-cuda vllm"),
#      MODELS_DIR (~/models/s1292: <repo name>/ per checkpoint), DELETE_AFTER (0; 1 deletes each checkpoint after its runs,
#      for small disks), OUT_DIR (bench/results/s1292/<host>), DRY_RUN (1: print the plan only),
#      plus everything bench/s1251_matrix.sh reads (LLAMA_DIR, LLAMA_BUILD, LLAMA_CUDA, VLLM_VENV, VLLM_METAL_VENV, REPS,
#      BATCH, SHARPLIGHT_CLI, SHARPLIGHT_VK_DEVICES, ...).
# Output in OUT_DIR: the s1251 result files (named <engine>_<model>-<row>.*), status.tsv (one line per name / engine: ok |
# partial | fail | n/a | skipped, points measured, note) and checkpoints.tsv (name, engine, repo, file).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(cd "$HERE/.." && pwd)"
HOST=$(hostname -s 2>/dev/null || hostname)
export OUT_DIR=${OUT_DIR:-$BENCH/results/s1292/$HOST}; mkdir -p "$OUT_DIR"
MODELS_DIR=${MODELS_DIR:-$HOME/models/s1292}
MODELS=${MODELS:-qwen27b e4b}; ROWS=${ROWS:-}; ENGINES=${ENGINES:-}
DEFAULT_CTXS=${CTXS:-512 4096 16384 32768}
[ $# -gt 0 ] || { sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 1; }
BACKENDS=("$@")
STATUS=$OUT_DIR/status.tsv; CKPTS=$OUT_DIR/checkpoints.tsv
touch "$STATUS" "$CKPTS"

has() { case " $1 " in *" $2 "*) return 0 ;; esac; return 1; }
# Metal (needs has(); before #1294 attempt 7 this line ran before has() existed, so the lock stayed on): the mapped-file prefault mlocks the sources of uploaded (repacked Q8_0) weights too, so a Q8_0 GGUF is wired twice
# (gemma-4-E4B-it-Q8_0: 8.2 GB locked + 8.7 GB resident) and hangs the 16 GB Mac mini (kernel watchdog panic, #1294, #1307).
# The lock only speeds up cold loads; it does not change the measured prefill / decode.
# Weights are also copied into Metal buffers (SHARPLIGHT_MTL_NO_COPY=0) rather than wrapping the mapped file, so the file's pages stay
# evictable page cache: gemma-4-E4B-it-Q8_0 then peaks at 10.0 GB wired at 512 tokens. Neither switch changes the kernels that run.
if has "${BACKENDS[*]}" metal; then
  export SHARPLIGHT_MTL_PREFAULT_LOCK=${SHARPLIGHT_MTL_PREFAULT_LOCK:-0} SHARPLIGHT_MTL_NO_COPY=${SHARPLIGHT_MTL_NO_COPY:-0}
fi

# Replaces the line of <name> <engine> in a tsv file (re-runs overwrite their old status).
record() {
  local file=$1 name=$2 eng=$3; shift 3
  awk -F'\t' -v n="$name" -v e="$eng" '!($1 == n && $2 == e)' "$file" > "$file.tmp"
  printf '%s\t%s' "$name" "$eng" >> "$file.tmp"; printf '\t%s' "$@" >> "$file.tmp"; echo >> "$file.tmp"
  mv "$file.tmp" "$file"
}

# Number of context points with a result, and the first error line, for one engine run.
points() {
  local eng=$1 name=$2
  case $eng in
    sharplight-*) cat "$OUT_DIR/${eng}_$name.txt" 2> /dev/null | grep -c 'per run: prefill' ;;
    llama-*) python3 -c "import json,sys; print(sum(json.loads(l).get('n_gen', 0) > 0 for l in open(sys.argv[1]) if l.startswith('{')))" \
      "$OUT_DIR/${eng}_$name.jsonl" 2> /dev/null || echo 0 ;;
    vllm*) python3 -c "import json,sys; print(sum(k.startswith('tg') for k in json.load(open(sys.argv[1]))['results']))" \
      "$OUT_DIR/${eng}_$name.json" 2> /dev/null || echo 0 ;;
  esac
}
first_error() {
  local eng=$1 name=$2 f
  case $eng in
    sharplight-*) f=$(ls -t "$OUT_DIR/${eng}_${name}"_*.err 2> /dev/null | head -1) ;;
    *) f=$OUT_DIR/${eng}_$name.log ;;
  esac
  [ -n "$f" ] && [ -f "$f" ] && grep -v -E 'WARNING|Traceback' "$f" | grep -E -i -m1 'error|exception|not supported|unsupported|out of memory|does not fit|no room|failed' \
    | cut -c1-200 | tr '\t' ' '
}

if [ "${DRY_RUN:-0}" != 1 ] && ! [ -x "${SHARPLIGHT_CLI:-$BENCH/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}" ]; then
  echo "building samples/Sharplight.Cli (Release)"
  nice -n 10 dotnet build "$BENCH/../samples/Sharplight.Cli" -c Release -v q > /dev/null || exit 1
fi

grep -v '^#' "$HERE/models.tsv" | while IFS=$'\t' read -r model family row format repo file engines; do
  [ -n "$model" ] || continue
  has "$MODELS" "$model" || continue
  [ -z "$ROWS" ] || has "$ROWS" "$row" || continue
  name=$model-$row
  ctx_var=CTXS_$model; ctxs_spec=${!ctx_var:-$DEFAULT_CTXS}; ctxs=$ctxs_spec
  plan=()
  for b in "${BACKENDS[@]}"; do
    if has "${engines//,/ }" sl && [ "$format" != mlx ]; then plan+=("sharplight-$b"); fi
    if has "${engines//,/ }" llama && [ "$format" = gguf ]; then plan+=("llama-$b"); fi
    if has "${engines//,/ }" vllm; then
      case $b/$format in
        cuda/hf) plan+=(vllm) ;;
        metal/mlx) plan+=(vllm-metal) ;;
        vulkan/hf) [ "${DRY_RUN:-0}" = 1 ] || record "$STATUS" "$name" vllm-vulkan n/a 0 "vLLM has no Vulkan backend" ;;
      esac
    fi
  done
  [ ${#plan[@]} -gt 0 ] || continue
  dest=$MODELS_DIR/${repo#*/}
  for eng in "${plan[@]}"; do
    # an engine left out of ENGINES keeps the status of an earlier run (#1293); "skipped" only when it has none
    if [ -n "$ENGINES" ] && ! has "$ENGINES" "$eng"; then
      awk -F'\t' -v n="$name" -v e="$eng" '$1 == n && $2 == e { f = 1 } END { exit !f }' "$STATUS" ||
        record "$STATUS" "$name" "$eng" skipped 0 "not in ENGINES"
      continue
    fi
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "plan: $eng $name ($repo ${file/#-/}) CTXS=\"$ctxs\""; continue; fi
    mp=$(python3 -I "$HERE/fetch.py" "$repo" "$file" "$dest" < /dev/null) || {
      record "$STATUS" "$name" "$eng" fail 0 "download of $repo failed"; continue; }
    record "$CKPTS" "$name" "$eng" "$repo" "$file"
    if has "$ctxs_spec" max; then
      mx=$(python3 -I "$HERE/max_ctx.py" "$mp" 128 < /dev/null) || { record "$STATUS" "$name" "$eng" fail 0 "no context limit in $mp"; continue; }
      ctxs=${ctxs_spec//max/$mx}
    fi
    echo "== $eng $name ($mp) CTXS=\"$ctxs\""
    CTXS=$ctxs "$BENCH/s1251_matrix.sh" "$eng" "$name" "$mp" < /dev/null
    n=$(points "$eng" "$name"); want=$(echo $ctxs | wc -w | tr -d ' ')
    if [ "$n" -ge "$want" ]; then st=ok; elif [ "$n" -gt 0 ]; then st=partial; else st=fail; fi
    note=""; [ "$st" = ok ] || note=$(first_error "$eng" "$name")
    record "$STATUS" "$name" "$eng" "$st" "$n/$want" "${note:-}"
    echo "   -> $st ($n/$want points) ${note:-}"
  done
  if [ "${DELETE_AFTER:-0}" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
    if [ "$file" = - ]; then rm -rf "$dest"
    else
      # a split GGUF (<stem>-00001-of-0000N.gguf, fetch.py) goes with all of its shards
      case $file in *-00001-of-[0-9][0-9][0-9][0-9][0-9].gguf) rm -f "$dest/${file%-00001-of-*}"-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9].gguf ;; esac
      rm -f "$dest/$file"; rmdir "$dest" 2> /dev/null
    fi
  fi
done
echo "status: $STATUS; tables: python3 bench/s1292/table.py $(dirname "$OUT_DIR")"
