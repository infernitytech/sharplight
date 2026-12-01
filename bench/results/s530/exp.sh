#!/bin/bash
export DOTNET_ROOT=$HOME/.dotnet
S=$PWD/samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
P=$(python3 -c "print(' '.join(['The history of computing spans centuries, from the abacus to mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits.']*16))")
for e in "$@"; do for r in 1 2; do
  echo "exp=$e run=$r load=$(cut -d' ' -f1 /proc/loadavg) $(SL_EXP=$e SHARPLIGHT_CPU_PROFILE=1 $S $M --cpu -p "$P" -n 128 --temp 0 2>&1 | grep -E '^prompt:|CodebookMatMul' | tr '\n' ' ' | tr -s ' ')"
done; done
