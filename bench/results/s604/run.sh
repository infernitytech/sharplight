#!/bin/bash
# benchmarks §321 (#604): BatchBench greedy steps, CUDA row-invariant matvec rows per workgroup new (4 / dual 2) against old
# (SHARPLIGHT_CUDA_MV_INVARIANT_ROWS=0) and the plain compile; ROUNDS rounds, the order reversed every other round.
# usage: ROUNDS=2 SIZES=1,2,3,4 bench/results/s604/run.sh <model> ...   (run from the repository root after building bench/BatchBench)
for r in $(seq 1 ${ROUNDS:-2}); do
  for M in "$@"; do
    echo "# round $r $(basename $M)"
    cfgs=("new:SHARPLIGHT_ROW_INVARIANT=4" "old:SHARPLIGHT_ROW_INVARIANT=4 SHARPLIGHT_CUDA_MV_INVARIANT_ROWS=0" "plain:SHARPLIGHT_ROW_INVARIANT=0")
    [ $((r % 2)) = 0 ] && cfgs=("${cfgs[2]}" "${cfgs[1]}" "${cfgs[0]}")
    bench/results/s238/sweep.sh $M "${cfgs[@]}"
  done
done
