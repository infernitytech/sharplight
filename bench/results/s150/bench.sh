#!/bin/bash
CLI=/home/bglueck/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
P=${1:-512}
for round in 1 2; do
for m in Qwen3-0.6B-Q8_0 Llama-3.2-1B-Instruct-Q4_K_M; do
for isa in avx512vnni avx512 avxvnni avx2 v128; do
for g in 1 0; do
  r=$(SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM=$g SHARPLIGHT_CPU_THREADS=16 taskset -c 0-15 dotnet $CLI ~/models/gguf/$m.gguf --cpu --bench $P 2>&1 | tail -1)
  pf=$(echo "$r" | grep -o "best [0-9]* ms = [0-9.]* tok/s" | head -1 | awk '{print $5}')
  dc=$(echo "$r" | grep -o "decode: best [0-9.]*" | awk '{print $3}')
  echo "$round $m $isa gemm=$g prefill=$pf decode=$dc"
done; done; done; done
