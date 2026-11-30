#!/bin/bash
# MoE integer-GEMM item threshold on the VNNI tiers (#309): best prefill of 5 (--bench P) for each
# SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS, 16 threads on cores 0-15 (one per physical core of a 9950X).
# usage: bench/results/s174/threshold.sh > bench/results/s174/threshold.txt
CLI=${CLI:-samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
MODELS=${MODELS:-"$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf $HOME/models/gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf"}
for r in ${ROUNDS:-1 2 3}; do for isa in ${ISAS:-avx512vnni avxvnni avx512}; do for m in $MODELS; do for p in ${PROMPTS:-64 128 512}; do
  for n in ${ITEMS:-5 6 8 12 16}; do
    out=$(SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=$n SHARPLIGHT_CPU_THREADS=16 taskset -c ${CORES:-0-15} \
      dotnet $CLI $m --cpu --batch 512 --bench $p 2>&1 | grep -o "prefill $p tok: best [0-9]* ms = [0-9.]* tok/s")
    echo "$r $isa $(basename $m .gguf) P=$p min_items=$n ${out#prefill $p tok: } load=$(cut -d' ' -f1 /proc/loadavg)"
  done
done; done; done; done
