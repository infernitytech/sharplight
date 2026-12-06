#!/bin/bash
# #1899: one harness binary held at the power cap for ~SEC seconds of back-to-back launches (after the harness's own 5 cold launches):
# µs and NVML mJ per launch, W, SM clock. usage: cap.sh ./binary rows [label]
b=$1; T=$2; SEC=${SEC:-8}
us=$(NOCHECK=1 SUSN=50 $b $T 2 | grep -oE 'sustained [0-9.]+' | cut -d' ' -f2)
n=$(python3 -c "print(max(200, int($SEC * 1e6 / $us)))")
out=$(NOCHECK=1 SUSN=$n $b $T 3)
echo "ours ${3:-$b} T=$T n=$n $(echo "$out" | grep yhash) $(echo "$out" | tail -1 | grep -oE 'energy [0-9.]+ mJ/launch avg [0-9]+ W( clk [0-9]+ MHz)?|sustained [0-9.]+ us' | tr '\n' ' ')"
sleep ${COOL:-15}
