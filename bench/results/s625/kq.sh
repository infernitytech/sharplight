#!/bin/bash
# usage: kq.sh <runs> [threads...]; interleaves SHARPLIGHT_CPU_PIN=0|core|cache (#625) for Qwen3-0.6B Q8_0 decode (128 tokens) with
# the prompt of s622/ab.sh; the variant order rotates per run. Run from the repository root.
export DOTNET_ROOT=$HOME/.dotnet
S=$PWD/samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=${M:-~/models/gguf/Qwen3-0.6B-Q8_0.gguf}
P=$(python3 -c "print(' '.join(['The history of computing spans centuries, from the abacus to mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits.']*16))")
runs=$1; shift
for r in $(seq 1 $runs); do for t in "$@"; do
  case $((r % 3)) in 0) o="0 core cache";; 1) o="core cache 0";; 2) o="cache 0 core";; esac
  for p in $o; do
  echo "threads=$t dense=0 pin=$p run=$r load=$(cut -d' ' -f1 /proc/loadavg) $(SHARPLIGHT_CPU_PIN=$p SHARPLIGHT_CPU_THREADS=$t $S $M --cpu -p "$P" -n 128 --temp 0 2>&1 | grep -aE '^prompt:' | tr '\n' ' ' | tr -s ' ')"
done; done; done
