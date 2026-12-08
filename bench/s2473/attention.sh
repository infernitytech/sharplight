#!/bin/bash
# #2473: GPU watts of Qwen3-4B's decode attention launch alone (attention.slang:decode, 32 query heads on 8 KV heads of 128, f16 K / V
# caches) in a sustained loop (bench/s2465/klass.swift) from the kernel a decode run dumped, at KEYS cached keys.
# usage: bench/s2473/attention.sh <dump dir or attention_decode_*.metal> <label> [keys ...]     (default keys: 16384)
#   env: OUT (default $SHARPLIGHT_SCRATCH/s2473), SECONDS_PER_PHASE (4), SPLITS (key ranges of the launch's grid, default 6: the
#   M6's wave of 48 workgroups over 8 workgroups per range; ranges beyond the kernel's own split count exit at once)
#   dump dir: SHARPLIGHT_MTL_DUMP_SOURCE=<dir> sharplight <Qwen3-4B-4bit> --provider metal --bench 1 ... (plus the switches of the form)
# The run-time table holds n_past = keys - 1; the arrival counters start at zero and the kernel's fused combine resets them.
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2473}; mkdir -p "$OUT"
D=$1; L=$2; shift 2
[ -d "$D" ] && D=$(ls "$D"/attention_decode_[0-9a-f]*.metal | grep -v decode_combine | head -1)
[ -x "$OUT/klass" ] || swiftc -O "$ROOT/bench/s2465/klass.swift" -o "$OUT/klass" || exit 1
[ -x "$OUT/gpu_power" ] || clang -O2 -o "$OUT/gpu_power" "$ROOT/bench/s2435/gpu_power.c" -framework CoreFoundation -lIOReport || exit 1
PHASES=()
for KEYS in "${@:-16384}"; do
  KV=$((KEYS * 8 * 128))
  PHASES+=("attn$KEYS@$D@8x1x${SPLITS:-6}@36@f32:4096,f16:$KV,f16:$KV,f32:4096,f32:$((64 * 32 * 132)),f32:32,u32s:$((KEYS - 1))/0/0/0,zero:256,u32:1,u32:0")
done
"$OUT/gpu_power" 100 --states > "$OUT/attn_$L.pw" & PW=$!
python3 "$ROOT/tools/gpu_lock.py" -- "$OUT/klass" ${SECONDS_PER_PHASE:-4} "${PHASES[@]}" > "$OUT/attn_$L.out"
kill $PW
python3 "$ROOT/bench/s2445/gov_join.py" "$OUT/attn_$L.out" "$OUT/attn_$L.pw"
