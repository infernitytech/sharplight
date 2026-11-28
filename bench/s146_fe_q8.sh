#!/bin/bash
# Gemma 4 31B Q4_K_M prefill on Vulkan (docs/benchmarks.md section 146): q8_0 caches on the register-softmax `fe` (head sizes 256 and 512)
# against a baseline build (BASE_CLI, e.g. a main worktree: q8_0 prompts on `fa` at 256 and the per-(head, query) kernel at 512), f16 for
# reference, llama.cpp's Vulkan build with the same cache types, and the 128K f16 prefill with 16- and 32-key `fe` tiles at head size 512
# (SHARPLIGHT_ATTN_FE_WIDE_KEYS) next to our CUDA path.
# usage: s146_fe_q8.sh <out dir> <gguf> [parts: q8 f16 llama 128k]   env: BASE_CLI, LLAMA_VK (llama.cpp Vulkan build dir), RUN_TIMEOUT (3600 s)
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:?out dir}; MODEL=${2:?gguf}; shift 2; PARTS=${*:-q8 f16 llama 128k}; T=${RUN_TIMEOUT:-3600}
mkdir -p "$OUT"
CLI=$HERE/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
BASE=${BASE_CLI:-}
"$HERE/gpu_check.sh" >> "$OUT/gpu.txt" 2>&1
# sl <cli> <n> <name> <repeats> [env...]: --bench n on Vulkan (KVARGS: cache type).
sl() { local cli=$1 n=$2 name=$3 rep=$4; shift 4; env SHARPLIGHT_BENCH_PREFILL_REPEATS=$rep "$@" timeout "$T" "$cli" "$MODEL" --provider ${PROVIDER:-vulkan} \
  --bench "$n" --ctx $((n + 256)) $KVARGS > "$OUT/sl_${n}_$name.txt" 2>&1; "$HERE/gpu_check.sh" >> "$OUT/gpu.txt" 2>&1; }
for part in $PARTS; do
  case $part in
    q8)
      for n in 8192 32768; do
        KVARGS="--kv-type q8_0" sl "$CLI" $n q8_0_fe 1
        # The baseline at 32K: one prefill (the per-(head, query) kernel takes minutes).
        [ -n "$BASE" ] && KVARGS="--kv-type q8_0" sl "$BASE" $n q8_0_base $([ $n = 8192 ] && echo 1 || echo 0)
      done ;;
    f16)
      for n in 8192 32768; do
        KVARGS="" sl "$CLI" $n f16 1
        [ -n "$BASE" ] && KVARGS="" sl "$BASE" $n f16_base 1
      done ;;
    llama)
      LD_LIBRARY_PATH=${LLAMA_VK:?LLAMA_VK} timeout "$T" "$LLAMA_VK/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 8192,32768 -n 0 -r 2 > "$OUT/llama_vk_q8_0.txt" 2>&1
      LD_LIBRARY_PATH=$LLAMA_VK timeout "$T" "$LLAMA_VK/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 8192,32768 -n 0 -r 2 > "$OUT/llama_vk_f16.txt" 2>&1 ;;
    128k)
      KVARGS="" sl "$CLI" 131072 f16_keys16 0 SHARPLIGHT_ATTN_FE_WIDE_KEYS=16
      KVARGS="" sl "$CLI" 131072 f16_keys32 0 SHARPLIGHT_ATTN_FE_WIDE_KEYS=32
      KVARGS="" PROVIDER=cuda sl "$CLI" 131072 f16_cuda 0 ;;
  esac
done
grep -H -o 'prefill [0-9]* tok: best [0-9]* ms = [0-9.]* tok/s\|per run: prefill [0-9.]* ± [0-9.]* tok/s of [0-9]*' "$OUT"/sl_*.txt
