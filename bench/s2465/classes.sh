#!/bin/bash
# #2465: GPU watts per weight launch class of Qwen3-4B's decode step (hidden 2560, FFN 9728, q / k / v 4096 + 1024 + 1024, vocabulary
# 151936; q4_1_g64), each class alone in a sustained loop (klass.swift) from the kernels a decode run dumped.
# usage: bench/s2465/classes.sh <dump dir> <label>      env: OUT (default $SHARPLIGHT_SCRATCH/s2465), SECONDS_PER_PHASE (4), QKV_GROUPS (threadgroups
#   of the q / k / v launch, default 3072: 8 SIMD-groups per row, 2 rows per team; 1536 with 4 SIMD-groups per row, #2473)
#   dump dir: SHARPLIGHT_MTL_DUMP_SOURCE=<dir> sharplight <Qwen3-4B-4bit> --provider metal --bench 1 ... (add the SHARPLIGHT_MTL_MV_* switches of the form to measure)
# Kernels are found by their shape constants (ROW_BYTES = K / 64 * 36 and N), so the hashes in the file names need not be known.
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2465}; mkdir -p "$OUT"
D=$1; L=$2
[ -x "$OUT/klass" ] || swiftc -O "$HERE/klass.swift" -o "$OUT/klass" || exit 1
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$ROOT/bench/s2435/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1
# find <file glob> <constant> <constant>: the one dumped kernel holding both constants
find_kernel() { grep -l "$2" "$D"/$1 | xargs grep -l "$3" | head -1; }
GATEUP=$(find_kernel 'matmul_dual_matvec_sk_*.metal' 9728U 1440U)
DOWN=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 5472U 2560U)
O=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 2304U 2560U)
QKV=$(find_kernel 'matmul_matvec_sk_multi_*.metal' 4096U 1024U)
LOGITS=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 151936U 1440U)
"$OUT/gpu_power" 100 --states > "$OUT/classes_$L.pw" & PW=$!
python3 "$ROOT/tools/gpu_lock.py" -- "$OUT/klass" ${SECONDS_PER_PHASE:-4} \
  "gateup@$GATEUP@9728@36@f32:2560,g64:9728x2560,g64:9728x2560,f32:9728,u32:1" \
  "down@$DOWN@1280@36@f32:9728,g64:2560x9728,f32:2560,u32:1" \
  "qkv@$QKV@${QKV_GROUPS:-3072}@36@f32:2560,g64:4096x2560,f32:4096,f32:4096,g64:1024x2560,g64:1024x2560,f32:1024,f32:1024,u32:1" \
  "o@$O@1280@36@f32:4096,g64:2560x4096,f32:2560,u32:1" \
  "logits@$LOGITS@75968@4@f32:2560,g64:151936x2560,f32:151936,u32:1" > "$OUT/classes_$L.out"
kill $PW
python3 "$ROOT/bench/s2445/gov_join.py" "$OUT/classes_$L.out" "$OUT/classes_$L.pw"
