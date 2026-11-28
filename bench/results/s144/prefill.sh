#!/bin/bash
# Section 144: prefill with experts on disk, 512-row passes against the automatic choice (2048 with experts on disk), CPU and CUDA split.
# Usage: bench/results/s144/prefill.sh <model.gguf> <prompt file> [out dir]
M=$1; P="$(cat "$2")"; R=${3:-bench/results/s144}
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
run() { name=$1; shift; "$CLI" "$M" "$@" --cpu-offload --gpu-mem 6 --experts-on-disk --ctx 4096 --chat -p "$P" -n 64 > "$R/$name.log" 2>&1; }
for c in 1.3G 4G; do
  SHARPLIGHT_EXPERT_PREDICT=0 run cpu_${c}_pred0_b512 --cpu --expert-cache $c --batch 512
  SHARPLIGHT_EXPERT_PREDICT=0 run cpu_${c}_pred0_auto --cpu --expert-cache $c
  run cpu_${c}_pred1_b512 --cpu --expert-cache $c --batch 512
  run cpu_${c}_pred1_auto --cpu --expert-cache $c
  run cuda_${c}_pred1_b512 --provider cuda --expert-cache $c --batch 512
  run cuda_${c}_pred1_auto --provider cuda --expert-cache $c
done
"$CLI" "$M" --cpu --cpu-offload --gpu-mem 6 --ctx 4096 --batch 512 --chat -p "$P" -n 64 > "$R/cpu_resident_b512.log" 2>&1
"$CLI" "$M" --cpu --cpu-offload --gpu-mem 6 --ctx 4096 --batch 2048 --chat -p "$P" -n 64 > "$R/cpu_resident_b2048.log" 2>&1
