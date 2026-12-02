#!/bin/bash
# usage: llm.sh <tag> <model> label=ENV...   mixed steps (decode + prompt rows), GPU ms min of 10
B=~/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/bench/BatchBench/bin/Release/net11.0/BatchBench
tag=$1; M=$2; shift 2
for arm in "$@"; do
  label=${arm%%=*}; e=$(echo ${arm#*=} | tr ',' ' ')
  env $e timeout 1500 $B $M --provider cuda --slots 32 --ctx 1280 --depth 256 --batch 2048 --modes greedy --reps 10 --text \
    --mixed ${MIX:-16+48,16+64,16+98,16+122,16+160,16+176,16+224,16+240,13+240,16+496} > ~/scratch/i559/${tag}_$label.txt 2>&1
done
