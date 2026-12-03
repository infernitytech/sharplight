#!/bin/bash
# Order-alternating, unprofiled prefill A/B of the chunked Wkv7 form (#482): wall_ab.sh <sharplight binary> <out.txt> <rounds> [models dir]
# TS="128 160 192" overrides the row counts.
# Each line: model T round chunk prefill-best-ms(median of 5) tok/s. Single process per measurement.
B=$1; OUT=$2; ROUNDS=$3; M=${4:-$HOME/models/gguf}; TS=${TS:-64 96 128 192 256 512 2048 8192}
for r in $(seq 1 "$ROUNDS"); do
  for m in rwkv7-g1h-1.5b rwkv7-g1h-7.2b; do
    for T in $TS; do
      if (( r % 2 )); then o="0 1"; else o="1 0"; fi
      for c in $o; do
        l=$(SHARPLIGHT_WKV_CHUNK=$c "$B" "$M/$m"/*.gguf --provider cuda --bench "$T" --ctx $((T + 256)) --batch "$T" 2>&1 | grep '^prefill ')
        echo "$m T=$T round=$r chunk=$c $l" >> "$OUT"
      done
    done
  done
done
