#!/bin/bash
# #1428 end to end: prefill (s1251 protocol: --bench N --batch 2048, best / mean of 5), alternating rounds of the two-pass output gate
# (SHARPLIGHT_ELEMENTWISE_COPY=0: fused[Sigmoid,Mul] f32 rows + quantize_fp8) and #1148's row form writing the o projection's E4M3 rows (=1).
# usage: [PRECISION=strict|reduced] ab.sh <model> [rounds] > ab.txt
M=$1; R=${2:-3}; P=${PRECISION:-strict}; CLI=${SHARPLIGHT_CLI:-$(dirname "$0")/../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
for N in ${CTXS:-4096 32768}; do for r in $(seq "$R"); do for arm in two_pass row_form; do
  on=1; [ $arm = two_pass ] && on=0
  echo "N=$N round=$r $arm: $(SHARPLIGHT_ELEMENTWISE_COPY=$on "$CLI" "$M" --provider cuda --matrix-precision "$P" --bench "$N" --ctx $((N + 128)) --batch 2048 2>/dev/null | grep -E '^prefill' | grep -oE 'best [0-9]+ ms = [0-9.]+ tok/s|per run: prefill [0-9.]+ ± [0-9.]+' | tr '\n' ' ')"
done; done; done
