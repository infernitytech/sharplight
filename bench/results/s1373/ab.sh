#!/bin/bash
# #1373 end to end: prefill (s1251 protocol: --bench N --batch 2048, best / mean of 5), alternating rounds of f32 q / k / v
# (SHARPLIGHT_QKV_OUT_BF16=0) and the bf16 planes (=1), both under --matrix-precision reduced unless PRECISION says otherwise.
# usage: ab.sh <model> [rounds] > ab_<model>.txt
M=$1; R=${2:-3}; P=${PRECISION:-reduced}; CLI=${SHARPLIGHT_CLI:-$(dirname "$0")/../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
for N in ${CTXS:-4096 32768}; do for r in $(seq "$R"); do for arm in f32 bf16; do
  on=1; [ $arm = f32 ] && on=0
  echo "N=$N round=$r $arm: $(SHARPLIGHT_QKV_OUT_BF16=$on "$CLI" "$M" --provider cuda --matrix-precision "$P" --bench "$N" --ctx $((N + 128)) --batch 2048 2>/dev/null | grep -E '^prefill' | grep -oE 'best [0-9]+ ms = [0-9.]+ tok/s|per run: prefill [0-9.]+ ± [0-9.]+' | tr '\n' ' ')"
done; done; done
