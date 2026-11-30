#!/bin/bash
# MoE op time in prefill (#309): SHARPLIGHT_CPU_PROFILE=1 prefill-table MatMulId time (gate/up pair + down, summed over the
# bench's passes) for each item threshold, alternated per round; 16 threads on cores 0-15.
# usage: bench/results/s174/profile.sh > bench/results/s174/profile.txt
CLI=${CLI:-samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
MODELS=${MODELS:-"$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf $HOME/models/gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf"}
for r in ${ROUNDS:-1 2 3 4}; do for isa in ${ISAS:-avx512vnni avxvnni}; do for m in $MODELS; do for p in ${PROMPTS:-64 128}; do
  for n in ${ITEMS:-8 16}; do
    out=$(SHARPLIGHT_CPU_PROFILE=1 SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=$n SHARPLIGHT_CPU_THREADS=16 taskset -c ${CORES:-0-15} \
      dotnet $CLI $m --cpu --batch 512 --bench $p 2>&1)
    moe=$(echo "$out" | awk '/cpu profile T>1/ {on=1} on && /MatMulId/ {s += $(NF-4)} END {printf "%.1f", s}')
    best=$(echo "$out" | grep -o "prefill $p tok: best [0-9]* ms")
    echo "$r $isa $(basename $m .gguf) P=$p min_items=$n moe_ms=$moe ${best#prefill $p tok: } load=$(cut -d' ' -f1 /proc/loadavg)"
  done
done; done; done; done
