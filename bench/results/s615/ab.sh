#!/bin/bash
# usage: ab.sh <runs> [threads...]; interleaves the old per-claim and the new per-range completion count (X_OLD, a
# temporary experiment switch of #615, not in the code) for the TinyLlama AQLM 1x16 decode of §245.1 and its dense path.
export DOTNET_ROOT=$HOME/.dotnet
S=$PWD/samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
P=$(python3 -c "print(' '.join(['The history of computing spans centuries, from the abacus to mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits.']*16))")
runs=$1; shift
for r in $(seq 1 $runs); do for t in "$@"; do for d in 0 1; do for o in 1 0; do
  echo "threads=$t dense=$d old=$o run=$r load=$(cut -d' ' -f1 /proc/loadavg) $(X_OLD=$o SHARPLIGHT_CPU_THREADS=$t SHARPLIGHT_AQLM_DENSE=$d $S $M --cpu -p "$P" -n 128 --temp 0 2>&1 | grep -aE '^prompt:' | tr '\n' ' ' | tr -s ' ')"
done; done; done; done
