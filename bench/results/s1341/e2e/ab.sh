#!/bin/bash
# #1341 end to end: prefill (s1251 protocol: --bench N --batch 2048, best / mean of 5), alternating rounds of main's 128-row FP8 tiles
# (SHARPLIGHT_NATIVE_FP8_WIDE=0) and #1341's default. usage: ab.sh <model> [rounds] > ab_<model>.txt
M=$1; R=${2:-3}; CLI=${SHARPLIGHT_CLI:-$(dirname "$0")/../../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
for N in ${CTXS:-4096 32768}; do for r in $(seq "$R"); do for arm in main issue; do
  wide=1; [ $arm = main ] && wide=0
  echo "N=$N round=$r $arm: $(SHARPLIGHT_NATIVE_FP8_WIDE=$wide "$CLI" "$M" --provider cuda --bench "$N" --ctx $((N + 128)) --batch 2048 2>/dev/null | grep -E '^prefill' | grep -oE 'best [0-9]+ ms = [0-9.]+ tok/s|per run: prefill [0-9.]+ ± [0-9.]+' | tr '\n' ' ')"
done; done; done
