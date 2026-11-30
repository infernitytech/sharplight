#!/bin/bash
CLI=/home/bglueck/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
for isa in avx512vnni avx2 v128; do for m in Qwen3-0.6B-Q8_0 Llama-3.2-1B-Instruct-Q4_K_M; do for P in 6 8 12 16 24; do for mr in 32 5; do
 r=$(SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS=$mr SHARPLIGHT_CPU_THREADS=16 taskset -c 0-15 dotnet $CLI ~/models/gguf/$m.gguf --cpu --bench $P 2>&1 | tail -1 | grep -o 'median of 5: [0-9.]* ms' | awk '{print $4}')
 echo "$isa $m P=$P minrows=$mr median_ms=$r"
done; done; done; done
