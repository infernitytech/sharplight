#!/bin/bash
# Direct Q8_0 / Q4_K PackB (#321) end to end: SHARPLIGHT_CPU_PROFILE=1 prefill-table MatMulId time (summed over the bench's
# passes) and the best prefill, direct pack on / off alternated per round; 16 threads on cores 0-15.
# usage: bench/results/s178/ab.sh > bench/results/s178/ab.txt
CLI=${CLI:-samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
MODELS=${MODELS:-"$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf"}
for r in ${ROUNDS:-1 2 3 4}; do for isa in ${ISAS:-avx512vnni}; do for m in $MODELS; do for p in ${PROMPTS:-128 512}; do
  for d in 1 0; do
    out=$(SHARPLIGHT_CPU_PROFILE=1 SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM_DIRECT_PACK=$d SHARPLIGHT_CPU_THREADS=16 taskset -c ${CORES:-0-15} \
      dotnet $CLI $m --cpu --batch 512 --bench $p 2>&1)
    moe=$(echo "$out" | awk '/cpu profile T>1/ {on=1} on && /MatMulId/ {s += $(NF-4)} END {printf "%.1f", s}')
    mm=$(echo "$out" | awk '/cpu profile T>1/ {on=1} on && $1 ~ /^MatMul\./ {s += $(NF-4)} END {printf "%.1f", s}')
    best=$(echo "$out" | grep -o "prefill $p tok: best [0-9]* ms")
    echo "$r $isa $(basename $m .gguf) P=$p direct=$d moe_ms=$moe matmul_ms=$mm ${best#prefill $p tok: } load=$(cut -d' ' -f1 /proc/loadavg)"
  done
done; done; done; done
