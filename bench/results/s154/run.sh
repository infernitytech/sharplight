#!/bin/bash
# Benchmarks §154 (#210): the sizes of §137 that did not fit a 24 GB RTX 4090, Sharplight (BatchBench, --log shows what the decoder gave
# way on) against llama.cpp b11177, with the peak nvidia-smi memory of each run. The caller takes the GPU lock and pins one GPU
# (CUDA_VISIBLE_DEVICES, and SHARPLIGHT_VK_DEVICES for Vulkan, which also pins llama.cpp's Vulkan backend through GGML_VK_VISIBLE_DEVICES:
# unpinned it spreads the layers over every GPU); env: LLAMA_ROOT, GPU (nvidia-smi index of that GPU), PROV (cuda|vulkan),
# WHICH (both, sharplight or llama).
# usage: run.sh <gemma-4-31B-it-Q4_K_M.gguf> <Qwen3.8-27B-Q4_K_M.gguf> [out dir]
HERE="$(cd "$(dirname "$0")" && pwd)"; G=${1:?gemma gguf}; Q=${2:?qwen gguf}; OUT=${3:-$HERE}; PROV=${PROV:-cuda}; GPU=${GPU:-0}; WHICH=${WHICH:-both}
export GGML_VK_VISIBLE_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
BB=$HERE/../../BatchBench/bin/Release/net11.0/BatchBench
case $PROV in cuda) LDIR=$LLAMA_ROOT/runtime.llama-b11177-${LLAMA_CUDA_BUILD:-cuda12} ;; vulkan) LDIR=$LLAMA_ROOT/runtime.llama-b11177-vulkan ;; esac
peak() {   # runs "$@" and appends its output and the peak memory used on $GPU to $OUT/$name.txt
  local name=$1; shift
  case $WHICH:$name in sharplight:llama_*|llama:sl_*) return ;; esac
  (while true; do nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done > "$OUT/.smi") & local p=$!
  "$@" 2>&1 | grep -E 'decoder needs|^\| [0-9]|^\|[ ]+[0-9]|tg|rror|xception|fit' > "$OUT/$name.txt"
  kill $p; echo "peak MiB: $(sort -n "$OUT/.smi" | tail -1)" >> "$OUT/$name.txt"; rm -f "$OUT/.smi"
}
D=32768
peak "sl_gemma4-31b_d32k_$PROV" timeout 1800 "$BB" "$G" --provider "$PROV" --slots ${SLOTS:-1} --ctx $((D + 512)) --kv-tokens $((D + 1024)) --depth $D --batch 2048 \
  --sizes 1 --modes greedy --reps 20 --feedback --log
peak "llama_gemma4-31b_d32k_$PROV" env LD_LIBRARY_PATH="$LDIR" timeout 1800 "$LDIR/llama-bench" -m "$G" -ngl 99 -fa 1 -p 0 -n 64 -d $D -r 2
peak "sl_gemma4-31b_x16_$PROV" timeout 1800 "$BB" "$G" --provider "$PROV" --slots 16 --ctx 512 --depth 256 --sizes 1,16 --modes greedy \
  --warmup 64 --reps 64 --refill --feedback --log
peak "llama_gemma4-31b_x16_$PROV" env LD_LIBRARY_PATH="$LDIR" timeout 1800 "$LDIR/llama-batched-bench" -m "$G" -ngl 99 -fa 1 -c 5120 -b 2048 -ub 512 \
  -npp 256 -ntg 64 -npl 16,16
peak "sl_qwen38-27b_x48_$PROV" timeout 1800 "$BB" "$Q" --provider "$PROV" --slots 48 --ctx 512 --depth 256 --sizes 48 --modes greedy \
  --warmup 16 --reps 32 --refill --feedback --log
peak "llama_qwen38-27b_x48_$PROV" env LD_LIBRARY_PATH="$LDIR" timeout 1800 "$LDIR/llama-batched-bench" -m "$Q" -ngl 99 -fa 1 -c $((48 * 320)) -b 2048 -ub 512 \
  -npp 256 -ntg 64 -npl 48,48
