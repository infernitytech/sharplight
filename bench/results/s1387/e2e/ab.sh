#!/bin/bash
# #1387 end-to-end A/B: Qwen3.8-27B AWQ-INT4 prefill (CLI --bench N --batch 2048, best and median of 5), MQN_ZINT on (default) against
# SHARPLIGHT_NATIVE_MMQ_ZINT=0, ABBA (the arm order flips every round: the card heats up over a pair of runs), ROUNDS rounds, CTXS
# contexts -> stdout
cd "$(dirname "$0")"
CLI=${SHARPLIGHT_CLI:-../../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
M=${MODEL:-$HOME/models/s1292/Qwen3.8-27B-AWQ-INT4}
for r in $(seq ${ROUNDS:-4}); do
  if [ $((r % 2)) = 1 ]; then arms="1 0"; else arms="0 1"; fi
  for n in ${CTXS:-4096 32768}; do
    for zint in $arms; do
      line=$(SHARPLIGHT_NATIVE_MMQ_ZINT=$zint SHARPLIGHT_BENCH_DECODE_RUNS=1 "$CLI" "$M" --provider cuda --bench "$n" --ctx $((n + 128)) --batch 2048 < /dev/null 2> /dev/null | grep -E '^prefill')
      echo "round $r zint=$zint pp$n $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C load $(cut -d' ' -f1 /proc/loadavg): $line"
    done
  done
done
