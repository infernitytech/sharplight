#!/bin/bash
# #2422: upper bounds of the Gemma 4 decode norm launches (RTX 4090), BatchBench greedy, 30 steps; needs skip_launches.patch applied (never merge).
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> BB=<BatchBench> bench/results/s2422/ub.sh   ->  bench/results/s2422/ub/
O=bench/results/s2422/ub; mkdir -p $O
for r in 1 2; do
  $BB "$M" --provider cuda --slots 64 --ctx 2048 --depth 1792 --sizes 64 --modes greedy --reps 30 --text > $O/r64_none_$r.txt 2>&1
  SL2422_SKIP='RmsNorm+fused[Add' $BB "$M" --provider cuda --slots 64 --ctx 2048 --depth 1792 --sizes 64 --modes greedy --reps 30 --text > $O/r64_all_$r.txt 2>&1
  SL2422_SKIP='RmsNorm+fused[Add,Mul]+RmsNorm$' $BB "$M" --provider cuda --slots 64 --ctx 2048 --depth 1792 --sizes 64 --modes greedy --reps 30 --text > $O/r64_pli_$r.txt 2>&1
  $BB "$M" --provider cuda --slots 16 --ctx 4352 --depth 4096 --sizes 16 --modes greedy --reps 30 --text > $O/r16_${r}_none.txt 2>&1
  SL2422_SKIP='RmsNorm+fused[Add' $BB "$M" --provider cuda --slots 16 --ctx 4352 --depth 4096 --sizes 16 --modes greedy --reps 30 --text > $O/r16_${r}_all.txt 2>&1
done
grep -H "^| [0-9]" $O/*.txt
