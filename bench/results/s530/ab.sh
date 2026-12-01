#!/bin/bash
# usage: ab.sh <tag> <runs>; interleaves warm=1, warm=0, dense
export DOTNET_ROOT=$HOME/.dotnet
S=$PWD/samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
P=$(python3 -c "print(' '.join(['The history of computing spans centuries, from the abacus to mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits.']*16))")
for r in $(seq 1 $2); do for v in warm nowarm dense; do
  case $v in warm) w=1; d=0;; nowarm) w=0; d=0;; dense) w=0; d=1;; esac
  echo "$1 $v run=$r load=$(cut -d' ' -f1 /proc/loadavg) $(SHARPLIGHT_CPU_CODEBOOK_WARM=$w SHARPLIGHT_AQLM_DENSE=$d $S $M --cpu -p "$P" -n 128 --temp 0 2>&1 | grep -aE '^prompt:|^  CodebookMatMul' | tr '\n' ' ' | tr -s ' ')"
done; done
