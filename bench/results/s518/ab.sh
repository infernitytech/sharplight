#!/bin/bash
# usage (repo root): ab.sh <nvidia|radeon> <runs> [extra CLI args]; interleaves the codebook form and the dense fallback on Vulkan (benchmarks §243.4)
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/$1_icd.x86_64.json
S=$PWD/samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
P=$(python3 -c "print(' '.join(['The history of computing spans centuries, from the abacus to mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits.']*16))")
for r in $(seq 1 $2); do for d in 0 1; do
  echo "$1 dense=$d run=$r load=$(cut -d' ' -f1 /proc/loadavg) $(SHARPLIGHT_AQLM_DENSE=$d $S $M --provider vulkan -p "$P" -n ${N:-128} --temp 0 "${@:3}" 2>&1 | grep -aE '^prompt:|device|GiB' | tr '\n' ' ' | tr -s ' ')"
done; done
