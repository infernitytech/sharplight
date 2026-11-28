#!/bin/bash
# Section 144: three alternating repetitions of the 512-row / automatic (2048-row) pairs; take the best prompt time of each.
M=$1; P="$(cat "$2")"; R=${3:-bench/results/s144/rep}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
run() { name=$1; shift; "$CLI" "$M" "$@" --ctx 4096 --chat -p "$P" -n 64 > "$R/$name.log" 2>&1; }
for rep in 1 2 3; do
  for c in 1.3G 4G; do
    for b in 512 auto; do
      B=$([ $b = auto ] || echo "--batch $b")
      run cpu_${c}_b${b}_$rep --cpu --cpu-offload --gpu-mem 6 --experts-on-disk --expert-cache $c $B
      run cuda_${c}_b${b}_$rep --provider cuda --cpu-offload --gpu-mem 6 --experts-on-disk --expert-cache $c $B
    done
  done
  run resident_b512_$rep --cpu --cpu-offload --gpu-mem 6 --batch 512
  run resident_b2048_$rep --cpu --cpu-offload --gpu-mem 6 --batch 2048
done
echo finished > "$R/done"
