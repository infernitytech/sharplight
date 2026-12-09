#!/bin/bash
# #2486: GPU watts per weight launch class of Qwen3-4B's decode step on the MLX 8-bit / 6-bit files (q8_1_g64: 68-byte blocks of 64
# values, q6_1_g64: 52-byte blocks), each class alone in a sustained loop (bench/s2465/klass.swift) from the kernels a decode run dumped.
# usage: bench/s2486/classes.sh <dump dir> <label> <8|6>      env: OUT (default $SHARPLIGHT_SCRATCH/s2465), SECONDS_PER_PHASE (4)
#   dump dir: SHARPLIGHT_MTL_DUMP_SOURCE=<dir> sharplight <Qwen3-4B-8bit|6bit> --provider metal --bench 1 ... (with SHARPLIGHT_MTL_MV_G64B_SUB of the form)
# Kernels are found by their shape constants (ROW_BYTES = K / 64 * 68 or 52, and N), as bench/s2465/classes.sh.
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2465}; mkdir -p "$OUT"
D=$1; L=$2; BITS=$3
if [ "$BITS" = 8 ]; then F=q8g; BB=68; else F=q6g; BB=52; fi
RB2560=$((2560 / 64 * BB))U; RB9728=$((9728 / 64 * BB))U; RB4096=$((4096 / 64 * BB))U
[ "$OUT/klass" -nt "$ROOT/bench/s2465/klass.swift" ] || swiftc -O "$ROOT/bench/s2465/klass.swift" -o "$OUT/klass" || exit 1
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$ROOT/bench/s2435/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1
# find_kernel <file glob> <constant> <constant>: the one dumped kernel holding both constants
find_kernel() { grep -l "$2" "$D"/$1 | xargs grep -l "$3" | head -1; }
GATEUP=$(find_kernel 'matmul_dual_matvec_sk_*.metal' 9728U $RB2560)
DOWN=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' $RB9728 2560U)
O=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' $RB4096 2560U)
QKV=$(find_kernel 'matmul_matvec_sk_multi_*.metal' 4096U 1024U)
LOGITS=$(find_kernel 'matmul_matvec_sk_[0-9a-f]*.metal' 151936U $RB2560)
for k in "$GATEUP" "$DOWN" "$O" "$QKV" "$LOGITS"; do [ -n "$k" ] || { echo "a kernel was not found in $D" >&2; exit 1; }; done
"$OUT/gpu_power" 100 --states > "$OUT/classes_$L.pw" & PW=$!
python3 "$ROOT/tools/gpu_lock.py" -- "$OUT/klass" ${SECONDS_PER_PHASE:-4} \
  "gateup@$GATEUP@9728@36@f32:2560,$F:9728x2560,$F:9728x2560,f32:9728,u32:1" \
  "down@$DOWN@1280@36@f32:9728,$F:2560x9728,f32:2560,u32:1" \
  "qkv@$QKV@${QKV_GROUPS:-3072}@36@f32:2560,$F:4096x2560,f32:4096,f32:4096,$F:1024x2560,$F:1024x2560,f32:1024,f32:1024,u32:1" \
  "o@$O@1280@36@f32:4096,$F:2560x4096,f32:2560,u32:1" \
  "logits@$LOGITS@75968@4@f32:2560,$F:151936x2560,f32:151936,u32:1" > "$OUT/classes_$L.out"
kill $PW
python3 "$ROOT/bench/s2445/gov_join.py" "$OUT/classes_$L.out" "$OUT/classes_$L.pw"
