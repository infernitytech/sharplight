#!/bin/bash
# #439 / benchmarks §215.4: MULTI_BIAS q / k / v matvec on Vulkan, A/B with SHARPLIGHT_MULTI_MATVEC=0. Runs from the repository root.
# usage: bench/results/s215/vulkan/run.sh <out dir>; models under ~/models (Qwen2.5-7B-Instruct Q8_0 GGUF, Qwen2.5-1.5B-Instruct bf16).
# The logits files of both forms are compared here and not kept.
set -u
out=${1:-bench/results/s215/vulkan}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cli="dotnet samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll"
bb=bench/BatchBench/bin/Release/net11.0/BatchBench
declare -A models=([q7]=$HOME/models/gguf/Qwen2.5-7B-Instruct/Qwen2.5-7B-Instruct-Q8_0.gguf [q15]=$HOME/models/hf/Qwen2.5-1.5B-Instruct)
for name in q7 q15; do
  m=${models[$name]}
  for mm in 1 0; do
    export SHARPLIGHT_MULTI_MATVEC=$mm
    $cli "$m" --provider vulkan --exact-q8 true -p Hi --logits "$tmp/$name$mm.bin" > "$out/logits_${name}_mm$mm.txt" 2>&1
    $cli "$m" --provider vulkan --exact-q8 true --chat -n 200 -p "Explain how a steam engine works, step by step." > "$out/text_${name}_mm$mm.txt" 2> "$tmp/err"
    SHARPLIGHT_VK_PROFILE=1 $cli "$m" --provider vulkan --exact-q8 true --bench 64 > "$out/prof_${name}_mm$mm.txt" 2>&1
  done
  for mm in 1 0; do stat -c "$name mm$mm logits: %s bytes" "$tmp/$name$mm.bin"; sha256sum < "$tmp/$name$mm.bin"; done
  cmp "$tmp/${name}1.bin" "$tmp/${name}0.bin" && echo "$name logits bitwise identical"
  for pair in 1 2 3; do
    order="1 0"; [ $pair = 2 ] && order="0 1"
    for mm in $order; do
      export SHARPLIGHT_MULTI_MATVEC=$mm
      $bb "$m" --provider vulkan --exact-q8 1 --slots 2 --ctx 1024 --depth 256 --sizes 1 --modes greedy --reps 300 > "$out/bb_${name}_mm${mm}_$pair.txt" 2>&1
      $cli "$m" --provider vulkan --exact-q8 true --bench 64 > "$out/cli_${name}_mm${mm}_$pair.txt" 2>&1
    done
  done
done
# Default Q8_0 single rows (int-dot matvec): not served by MULTI_BIAS.
SHARPLIGHT_MULTI_MATVEC=1 SHARPLIGHT_VK_PROFILE=1 $cli "${models[q7]}" --provider vulkan --bench 64 > "$out/prof_q7_intdot.txt" 2>&1
