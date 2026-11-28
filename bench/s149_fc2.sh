#!/bin/bash
# Gemma 4 31B Q4_K_M on Vulkan (docs/benchmarks.md section 149): the flash attention on workgroup-scope cooperative matrices (`fc2`,
# SHARPLIGHT_ATTN_CM2=1) against `fe` at head size 512. Part `prof`: one 16K prefill per cache type with the per-kernel profile
# (SHARPLIGHT_VK_PROFILE=1: the `attention fc2` line is the ten global layers; for `fe` subtract the 50 window layers' `fe` time of the
# fc2 run). Part `tiles`: 8K prefills over SHARPLIGHT_ATTN_CM2_TILE shapes. Part `trace`: greedy 48 tokens after section 140's prompt.
# usage: s149_fc2.sh <out dir> <gguf> [parts: prof tiles trace]   env: PROMPT_FILE (default bench/results/s146/trace/prompt.txt)
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:?out dir}; MODEL=${2:?gguf}; shift 2; PARTS=${*:-prof tiles trace}
mkdir -p "$OUT"
CLI=$HERE/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
"$HERE/gpu_check.sh" >> "$OUT/gpu.txt" 2>&1
# sl <n> <name> [env...]: one profiled prefill of n tokens.
sl() { local n=$1 name=$2; shift 2; env SHARPLIGHT_BENCH_PREFILL_REPEATS=0 SHARPLIGHT_VK_PROFILE=1 SHARPLIGHT_VK_PIPELINE_STATS=1 "$@" timeout 1800 \
  "$CLI" "$MODEL" --provider vulkan --bench "$n" --ctx $((n + 256)) $KVARGS > "$OUT/sl_${n}_$name.txt" 2>&1; "$HERE/gpu_check.sh" >> "$OUT/gpu.txt" 2>&1; }
for part in $PARTS; do
  case $part in
    prof)
      for kv in f16 q8_0; do
        KVARGS=$([ $kv = q8_0 ] && echo "--kv-type q8_0")
        sl 16384 ${kv}_fe SHARPLIGHT_ATTN_CM2=0
        sl 16384 ${kv}_fc2 SHARPLIGHT_ATTN_CM2=1
      done ;;
    tiles)
      KVARGS=""
      for t in 64,32,128,128 32,32,128,128 32,32,64,64 64,32,64,64 32,32,256,128 32,32,512,64 32,64,128,128; do
        sl 8192 tile_$t SHARPLIGHT_ATTN_CM2=1 SHARPLIGHT_ATTN_CM2_TILE=$t
      done
      sl 8192 fe SHARPLIGHT_ATTN_CM2=0 ;;
    trace)
      PROMPT="$(cat "${PROMPT_FILE:-$HERE/results/s146/trace/prompt.txt}")"
      for kv in f16 q8_0; do
        for m in 0 1; do
          env SHARPLIGHT_ATTN_CM2=$m "$CLI" "$MODEL" --provider vulkan --ctx 2048 $([ $kv = q8_0 ] && echo "--kv-type q8_0") --chat -n 48 -p "$PROMPT" \
            --trace "$OUT/trace_${kv}_cm2_$m.json" > "$OUT/trace_${kv}_cm2_$m.txt" 2>&1
        done
      done ;;
  esac
done
grep -H -o 'prefill [0-9]* tok: best [0-9]* ms = [0-9.]* tok/s' "$OUT"/sl_*.txt
grep -H ' attention f[ce2]* T=' "$OUT"/sl_*.txt
