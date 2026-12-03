#!/bin/bash
# #1253: Qwen3.8-27B-FP8 2,048-row prompt step (8 x 256) profiles with #1229's bf16 delta-rule output on / off, alternated rounds
# (odd rounds on → off, even rounds off → on, against the Max-Q clock drift within a round). BatchBench as s1021/profile.sh (ONLY=sl).
# usage: [FROM=1] bench/results/s1253/prof.sh [last round]   (repository root, GPU idle, BatchBench Release built)
{
BB=bench/BatchBench/bin/Release/net11.0/BatchBench; M=${M:-$HOME/models/hf/Qwen3.8-27B-FP8}; O=bench/results/s1253/prof
for r in $(seq ${FROM:-1} ${1:-6}); do
  if [ $((r % 2)) = 1 ]; then V="1 0"; else V="0 1"; fi
  for v in $V; do
    SHARPLIGHT_DELTA_OUT_BF16=$v $BB "$M" --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text \
      --mixed 0+256x8 --profile 0 --profile-top 80 > $O/sl_prompt2048_bf16$v\_r$r.txt 2>&1
    echo "bf16=$v r$r: $(grep -m1 '^| 0 | 2048' $O/sl_prompt2048_bf16$v\_r$r.txt)"
  done
done
exit
}
