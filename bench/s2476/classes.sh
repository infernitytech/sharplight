#!/bin/bash
# #2476: GPU watts per weight launch class of Qwen3-4B Q5_K_M's decode step (hidden 2560, FFN 9728, q / k / v 4096 + 1024 + 1024,
# vocabulary 151936; Q5_K with Q6_K for half of the down projections, half of the v projections and the logits), each class alone in
# a sustained loop (bench/s2465/klass.swift) from the kernels a decode run dumped. As bench/s2474/classes.sh for the Q4_K_M file.
# usage: bench/s2476/classes.sh <dump dir> <label>      env: OUT (default $SHARPLIGHT_SCRATCH/s2476), SECONDS_PER_PHASE (4)
#   dump dir: SHARPLIGHT_MTL_DUMP_SOURCE=<dir> sharplight <Qwen3-4B-Q5_K_M.gguf> --provider metal --bench 1 ... (with the switches of the form to measure)
# Kernels are found by their shape constants (ROW_BYTES = K / 256 * 176 or 210, and N). Assumes the default layout (8 SIMD-groups per
# row, 2 rows per workgroup for single matrices, 1 for the dual gate / up).
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2476}; mkdir -p "$OUT"
D=$1; L=$2
[ -x "$OUT/klass" ] || swiftc -O "$ROOT/bench/s2465/klass.swift" -o "$OUT/klass" || exit 1
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$ROOT/bench/s2435/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1
# find_kernel <file glob> <constant> <constant>: the one dumped kernel holding both constants
find_kernel() { grep -l "$2" "$D"/$1 | xargs grep -l "$3" | head -1; }
GATEUP=$(find_kernel 'matmul_dual_matvec_sk_*.metal' 9728U 1760U)
DOWN5=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 6688U 2560U)
DOWN6=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 7980U 2560U)
O=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 2816U 2560U)
QKV=$(grep -l mw2_ "$D"/matmul_matvec_sk_multi_*.metal | xargs grep -l 4096U | head -1)
QK=$(grep -L mw2_ "$D"/matmul_matvec_sk_multi_*.metal | xargs grep -l 4096U | head -1)
V6=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 2100U 1024U)
LOGITS=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 151936U 2100U)
"$OUT/gpu_power" 100 --states > "$OUT/classes_$L.pw" & PW=$!
python3 "$ROOT/tools/gpu_lock.py" -- "$OUT/klass" ${SECONDS_PER_PHASE:-4} \
  "gateup_q5k@$GATEUP@9728@36@f32:2560,q5k:9728x2560,q5k:9728x2560,f32:9728,u32:1" \
  "down_q5k@$DOWN5@1280@18@f32:9728,q5k:2560x9728,f32:2560,u32:1" \
  "down_q6k@$DOWN6@1280@18@f32:9728,q6k:2560x9728,f32:2560,u32:1" \
  "o_q5k@$O@1280@36@f32:4096,q5k:2560x4096,f32:2560,u32:1" \
  "qkv_q5k@$QKV@3072@18@f32:2560,q5k:4096x2560,f32:4096,f32:4096,q5k:1024x2560,q5k:1024x2560,f32:1024,f32:1024,u32:1" \
  "qk_q5k@$QK@2560@18@f32:2560,q5k:4096x2560,f32:4096,f32:4096,q5k:1024x2560,f32:1024,u32:1" \
  "v_q6k@$V6@512@18@f32:2560,q6k:1024x2560,f32:1024,u32:1" \
  "logits_q6k@$LOGITS@75968@4@f32:2560,q6k:151936x2560,f32:151936,u32:1" > "$OUT/classes_$L.out"
kill $PW
python3 "$ROOT/bench/s2445/gov_join.py" "$OUT/classes_$L.out" "$OUT/classes_$L.pw"
