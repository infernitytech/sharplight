#!/usr/bin/env bash
# #2870: live transcription at real-time pace (512-sample pieces) on the Vulkan GPU with its own submission budget (0 on a discrete GPU) and with
# the integrated-GPU budget (250 ms, as on a DGX Spark GB10), at 32 / 320 / 1000 ms update intervals, plus the CPU. Two streams per process:
# the first one measures every run shape it meets.
# usage: bench/LiveStreamBench/sweep.sh [model.gguf] [wav]
set -euo pipefail
cd "$(dirname "$0")/../.."
model=${1:-$HOME/models/speech-gguf/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf}
wav=${2:-$HOME/models/audio/librivox-rotkaeppchen-de.wav}
bin=bench/LiveStreamBench/bin/Release/net11.0/LiveStreamBench
for clip in 7.18 1.7; do
  for interval in 32 320 1000; do
    for budget in 0 250; do
      echo "== vulkan clip $clip s interval $interval ms budget $budget ms"
      SHARPLIGHT_SUBMISSION_BUDGET_MS=$budget "$bin" "$model" "$wav" vulkan "$interval" 512 "$clip" de 2 | grep -E '^(run|load)'
    done
  done
  echo "== cpu clip $clip s interval 32 ms"
  "$bin" "$model" "$wav" cpu 32 512 "$clip" de 2 | grep -E '^(run|load)'
done
