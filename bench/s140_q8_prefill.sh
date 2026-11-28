#!/bin/bash
# Gemma 4 31B Q4_K_M 8K / 32K prompts over q8_0 / f16 caches on CUDA (docs/benchmarks.md section 140.3): Sharplight `--bench N` with the
# q8_0 caches on attn_prefill_native.cu (FN_KVQ8) and without (SHARPLIGHT_NATIVE_ATTN_Q8=0: head size 512 on the per-(head, query) kernel),
# f16 caches for reference, then llama-bench pp8192 / pp32768 with the same cache types (-r 2).
# usage: s140_q8_prefill.sh <out dir> <gguf>   env: LLAMA_ROOT, LLAMA_CUDA_BUILD (cuda13), RUN_TIMEOUT (3600 s)
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:?out dir}; MODEL=${2:?gguf}; T=${RUN_TIMEOUT:-3600}
mkdir -p "$OUT"
CLI=$HERE/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
LDIR=${LLAMA_ROOT:?LLAMA_ROOT}/runtime.llama-b11177-${LLAMA_CUDA_BUILD:-cuda13}
"$HERE/gpu_check.sh" >> "$OUT/gpu.txt" 2>&1
sl() { local n=$1 name=$2; shift 2; env SHARPLIGHT_BENCH_PREFILL_REPEATS=1 "$@" timeout "$T" "$CLI" "$MODEL" --provider cuda --bench "$n" \
  --ctx $((n + 256)) $KVARGS > "$OUT/sl_${n}_$name.txt" 2>&1; }
# The per-(head, query) kernel (q8_0_off) only at 8K: 32K takes ~6 minutes per prefill and the bench runs three.
for n in 8192 32768; do
  KVARGS="--kv-type q8_0" sl $n q8_0_native
  [ $n = 8192 ] && KVARGS="--kv-type q8_0" sl $n q8_0_off SHARPLIGHT_NATIVE_ATTN_Q8=0
  KVARGS="" sl $n f16
done
LD_LIBRARY_PATH=$LDIR timeout "$T" "$LDIR/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 8192,32768 -n 0 -r 2 > "$OUT/llama_q8_0.txt" 2>&1
LD_LIBRARY_PATH=$LDIR timeout "$T" "$LDIR/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -p 8192,32768 -n 0 -r 2 > "$OUT/llama_f16.txt" 2>&1
