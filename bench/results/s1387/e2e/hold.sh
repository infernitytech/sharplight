#!/bin/bash
# #1387 sustained 2,048-row prompt steps: BatchBench --mixed 0+2048 --hold-ms HOLD (back-to-back steps of a fresh 2,048-token prompt
# chunk), MQN_ZINT on against SHARPLIGHT_NATIVE_MMQ_ZINT=0, ABBA over ROUNDS rounds; nvidia-smi samples power / SM clock every 200 ms
# and the mean over the hold window is printed with the window's mean GPU ms per step -> stdout
cd "$(dirname "$0")"
BB=${BB:-../../../BatchBench/bin/Release/net11.0/BatchBench}
M=${MODEL:-$HOME/models/s1292/Qwen3.8-27B-AWQ-INT4}
HOLD=${HOLD:-30000}
for r in $(seq ${ROUNDS:-4}); do
  if [ $((r % 2)) = 1 ]; then arms="1 0"; else arms="0 1"; fi
  for zint in $arms; do
    smi=$(mktemp); nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm --format=csv,noheader,nounits -lms 200 > "$smi" &
    sp=$!
    stamp=$(SHARPLIGHT_NATIVE_MMQ_ZINT=$zint "$BB" "$M" --provider cuda --slots 2 --ctx 4096 --batch 2048 --sizes 1 --modes greedy \
      --mixed 0+2048 --reps 5 --hold-ms "$HOLD" < /dev/null 2>&1 > /dev/null | grep -E '^\[stamp\]' | tail -1)
    kill $sp; wait $sp 2> /dev/null
    # mean power / clock of the samples above 200 W (the hold window at the cap)
    pw=$(awk -F', ' '$2 > 200 { p += $2; c += $3; n++ } END { if (n) printf "%.0f W %.0f MHz (%d samples)", p / n, c / n, n }' "$smi"); rm -f "$smi"
    echo "round $r zint=$zint $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C load $(cut -d' ' -f1 /proc/loadavg): $stamp | $pw"
  done
done
