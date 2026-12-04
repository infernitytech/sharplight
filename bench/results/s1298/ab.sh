#!/bin/zsh
# #1298: rotated A/B of the IQ2 / IQ3 sub-block steps (SHARPLIGHT_MTL_MV_IQ_SUB=0 before, default after). Run from the repository root:
# bench/results/s1298/ab.sh <model.gguf> <rounds> <out.txt>
CLI=samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
M=$1; R=$2; O=$3; : > $O
for r in $(seq 1 $R); do
  for arm in $( (( r % 2 )) && echo "before after" || echo "after before"); do
    v=1; [[ $arm == before ]] && v=0
    echo "$arm $(SHARPLIGHT_MTL_MV_IQ_SUB=$v dotnet $CLI $M --provider metal --bench 512 --batch 2048 2>&1 | grep '^prefill' | sed -E 's/.*decode: best ([0-9.]+), median ([0-9.]+).*GPU ms\/step: best ([0-9.]+), median ([0-9.]+).*/decode_best \1 decode_median \2 gpu_best \3 gpu_median \4/')" >> $O
  done
done
