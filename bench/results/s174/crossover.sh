#!/bin/bash
# Expert item threshold (#309): MoeIntGemmTests.ItemThreshold with every expert on the integer GEMM (min_items=5) and every
# expert on the int-dot rows (min_items=1000000), alternated per round, per tier and thread count.
# usage: bench/results/s174/crossover.sh > bench/results/s174/crossover.txt
for r in ${ROUNDS:-1 2 3}; do for isa in ${ISAS:-avx512vnni avxvnni avx512 avx2}; do for th in ${THREADS:-1 8}; do for mi in 5 1000000; do
  cores=14; [ $th = 8 ] && cores=8-15
  SHARPLIGHT_CPU_THREADS=$th SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=$mi SHARPLIGHT_BENCH=1 taskset -c $cores \
    dotnet run --project tests/Sharplight.Cpu.Tests -c Release --no-build -- -method "*MoeIntGemmTests.ItemThreshold" 2>&1 \
    | grep -o "q[0-9a-z_]* K=.*" | sed "s/^/$r $isa threads=$th min_items=$mi load=$(cut -d' ' -f1 /proc/loadavg) /"
done; done; done; done
