#!/bin/bash
# at the power cap: ~SEC seconds of back-to-back launches per shape / variant at T rows
V=$1; T=${2:-8192}; SEC=${SEC:-8}
declare -A US=([o]=230 [dn]=660 [qkv]=340 [gu]=1300)
for k in o dn qkv gu; do for c in $V; do [ -x ./${k}_$c ] || continue
 n=$(( SEC * 1000000 / ${US[$k]} * 8192 / T )); out=$(NOCHECK=1 SUSN=$n ./${k}_$c $T 3 | tail -1)
 echo "$k $c n=$n $(echo "$out" | grep -oE 'energy [0-9.]+ mJ/launch avg [0-9]+ W clk [0-9]+ MHz|sustained [0-9.]+ us' | tr '\n' ' ')"; sleep 15; done; done
