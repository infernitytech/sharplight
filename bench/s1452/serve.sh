#!/bin/bash
# #1452 serving matrix: ONE server of one engine on one checkpoint, all phases of the protocol (bench/s1452/README.md).
#
# usage: serve.sh <engine> <label> <model> [extra server args...]
#   engine: sharplight-cuda | sharplight-vulkan | vllm | llama-cuda | llama-vulkan
#   label:  result prefix, e.g. qwen27b-fp8.sharplight-cuda (files: $OUT_DIR/<label>.<phase>_c<N>.json)
#
# The server is sized for the largest concurrency (Sharplight --slots, llama-server --parallel, vLLM --max-num-seqs) with CTX tokens
# per sequence, then bench/loadgen.py runs (streaming /v1/completions, random-word prompts unique per request, ignore_eos, greedy):
#   closed   closed loop at each concurrency of CONCS (all streams start together, each sends PER requests back to back)
#   poisson  open loop at each concurrency: Poisson arrivals at POISSON_FRACTION (0.7) of the requests / s this server reached in
#            its own closed loop at that concurrency, at most N requests in flight (TTFT counts from the arrival)
#   long     closed loop at LONG_CONC (16) streams with LONG_WORDS-word (~8K-token) prompts
#   textcheck  bench/textcheck.py: batched greedy texts (waves of 16 and 64) against single-request texts (#1021's identity check)
# env: OUT_DIR (required), CONCS ("1 4 16 64"), PROMPT_WORDS (1000, ~1K tokens), MAX_TOKENS (256), LONG_WORDS (8000), LONG_CONC (16),
#      CTX (9216), POISSON_FRACTION (0.7), PORT (18452), READY_TIMEOUT (1800 s), VLLM_VENV (~/.venvs/vllm; its python runs loadgen),
#      LLAMA_DIR (~/llama-ref/b12948), LLAMA_BUILD (b12948), LLAMA_CUDA (cuda12), SHARPLIGHT_SERVER (this checkout's Release CLI),
#      PHASES ("closed poisson long textcheck"), PER_SCALE (1; requests per stream x this).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; BENCH="$(cd "$HERE/.." && pwd)"
ENG=$1; LABEL=$2; MP=$3; shift 3; EXTRA=("$@")
OUT_DIR=${OUT_DIR:?set OUT_DIR}; mkdir -p "$OUT_DIR"
CONCS=${CONCS:-1 4 16 64}; PW=${PROMPT_WORDS:-1000}; MT=${MAX_TOKENS:-256}; LW=${LONG_WORDS:-8000}; LC=${LONG_CONC:-16}
CTX=${CTX:-9216}; FRAC=${POISSON_FRACTION:-0.7}; PORT=${PORT:-18452}
PHASES=${PHASES:-closed poisson long textcheck}
SLOTS=${SLOTS:-$(echo $CONCS $LC | tr " " "\n" | sort -n | tail -1)}
VLLM_VENV=${VLLM_VENV:-$HOME/.venvs/vllm}; PY=$VLLM_VENV/bin/python
LOG=$OUT_DIR/$LABEL.server.log
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
if curl -s -o /dev/null "localhost:$PORT" 2>/dev/null; then echo "port $PORT is in use" >&2; exit 2; fi
SRV_RE='^([^ ]*(python|dotnet)[^ ]* )?[^ ]*(sharplight(\.dll)? serve|vllm serve)|^[^ ]*llama-server'
if pgrep -f "$SRV_RE" > /dev/null; then echo "another server is running: $(pgrep -af "$SRV_RE" | cut -c1-120 | head -3)" >&2; exit 2; fi
set -m
case $ENG in
  sharplight-*)
    SRV=${SHARPLIGHT_SERVER:-$BENCH/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
    echo "# $(git -C "$HERE" rev-parse --short HEAD) $ENG ${EXTRA[*]:-}" > "$OUT_DIR/$LABEL.commit"
    SHARPLIGHT_LOAD_TIMING=1 "$SRV" serve "$MP" --provider "${ENG#sharplight-}" --slots "$SLOTS" --max-queue $((SLOTS * 4)) --ctx "$CTX" \
      --listen "http://127.0.0.1:$PORT" --temp 0 ${EXTRA[@]+"${EXTRA[@]}"} > "$LOG" 2>&1 & ;;
  llama-*)
    B=${ENG#llama-}; [ "$B" = cuda ] && B=${LLAMA_CUDA:-cuda12}
    L=${LLAMA_DIR:-$HOME/llama-ref/b12948}/runtime.llama-${LLAMA_BUILD:-b12948}-$B
    echo "# llama.cpp ${LLAMA_BUILD:-b12948} $B ${EXTRA[*]:-}" > "$OUT_DIR/$LABEL.commit"
    LD_LIBRARY_PATH=$L "$L/llama-server" -m "$MP" -ngl 99 -fa on --parallel "$SLOTS" -c $((SLOTS * CTX)) --port "$PORT" --no-webui --metrics \
      ${EXTRA[@]+"${EXTRA[@]}"} > "$LOG" 2>&1 & ;;
  vllm)
    # FlashInfer's JIT kernels (NVFP4, some attention variants) need nvcc: the CUDA 13.2 toolkit with gcc 15 (docs/notes/serving.md).
    export CUDA_HOME=${CUDA_HOME:-$HOME/.local/cuda-13.2} NVCC_CCBIN=/usr/bin/g++-15 CXX=/usr/bin/g++-15 CC=/usr/bin/gcc-15 MAX_JOBS=${MAX_JOBS:-6}
    echo "# vllm $("$PY" -c 'import vllm; print(vllm.__version__)' 2>/dev/null) ${EXTRA[*]:-}" > "$OUT_DIR/$LABEL.commit"
    PATH="$VLLM_VENV/bin:$CUDA_HOME/bin:$PATH" "$VLLM_VENV/bin/vllm" serve "$MP" --served-model-name m --max-model-len "$CTX" --max-num-seqs "$SLOTS" \
      --port "$PORT" --no-enable-prefix-caching ${EXTRA[@]+"${EXTRA[@]}"} > "$LOG" 2>&1 & ;;
  *) echo "unknown engine $ENG" >&2; exit 1 ;;
esac
SP=$!; T0=$SECONDS; OK=0
cleanup() { kill -- -$SP 2> /dev/null; sleep 3; kill -9 -- -$SP 2> /dev/null; wait $SP 2> /dev/null; }
trap cleanup EXIT
trap 'exit 130' INT TERM
while kill -0 $SP 2> /dev/null; do
  curl -sf "localhost:$PORT/health" > /dev/null 2>&1 && { OK=1; break; }
  [ $((SECONDS - T0)) -gt "${READY_TIMEOUT:-1800}" ] && break; sleep 2
done
echo "ready=$OK after $((SECONDS - T0)) s" | tee "$LOG.ready"
[ $OK = 1 ] || exit 4
# Requests per stream: about 30 s or more per cell on the 27B at 1-16 streams, three waves at 64; PER_SCALE multiplies them (small models).
per() { local n; case $1 in 1) n=6 ;; 4) n=4 ;; *) n=3 ;; esac; echo $((n * ${PER_SCALE:-1})); }
lg() { # out-json args...
  local out=$1; shift
  "$BENCH/gpu_check.sh" > "${out%.json}.gpu.txt"
  timeout 2400 "$PY" -I "$BENCH/loadgen.py" --url "http://127.0.0.1:$PORT" --model m --ignore-eos --metrics --gauges --max-tokens "$MT" "$@" \
    --json "$out" | cut -c1-300
}
# Seeds (#1918): every phase and concurrency gets its own --seed, so no prompt repeats across phases (warm-ups included; loadgen
# seeds the warm-up with SEED and worker i with SEED * 1000 + i, the open loop with SEED * 1000): closed 100 + N, Poisson 200 + N,
# long 3. A shared seed made worker i of every phase resend worker i's prompts, which the Sharplight / llama-server prefix caches
# answered (~25 % of the c4-c64 requests) while vLLM runs without one.
has() { case " $PHASES " in *" $1 "*) return 0 ;; esac; return 1; }
if has closed; then
  for N in $CONCS; do echo "== closed c$N"; lg "$OUT_DIR/$LABEL.closed_c$N.json" -c "$N" --per-worker "$(per $N)" --prompt-words "$PW" --seed $((100 + N)); done
fi
if has poisson; then
  for N in $CONCS; do
    C=$OUT_DIR/$LABEL.closed_c$N.json
    [ -f "$C" ] || { echo "no closed-loop result for c$N, no Poisson rate"; continue; }
    R=$(python3 -c "import json,sys; j=json.load(open(sys.argv[1])); print(f'{float(sys.argv[2]) * (j[\"requests\"] - j[\"errors\"]) / j[\"wall_s\"]:.4f}')" "$C" "$FRAC")
    echo "== poisson c$N rate $R/s"
    lg "$OUT_DIR/$LABEL.poisson_c$N.json" -c "$N" --per-worker "$(( $(per $N) + 1 ))" --prompt-words "$PW" --rate "$R" --seed $((200 + N))
  done
fi
if has long; then
  echo "== long c$LC"; lg "$OUT_DIR/$LABEL.long_c$LC.json" -c "$LC" --per-worker 2 --prompt-words "$LW" --seed 3
fi
if has textcheck; then
  echo "== textcheck"
  rm -f "$OUT_DIR/$LABEL.textcheck.FAIL"
  timeout 1800 "$PY" -I "$BENCH/textcheck.py" --url "http://127.0.0.1:$PORT" --model m --waves 16,64 --json "$OUT_DIR/$LABEL.textcheck.json" > "$OUT_DIR/$LABEL.textcheck.txt" 2>&1 \
    || { echo "TEXT CHECK FAILED, see $LABEL.textcheck.json" | tee "$OUT_DIR/$LABEL.textcheck.FAIL"; }
fi
cleanup; trap - EXIT; sleep 5
echo "done $LABEL"
