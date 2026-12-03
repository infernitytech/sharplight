#!/bin/bash
# #1253: Qwen3.8-27B-FP8 prompt steps of 512 / 1,024 / 4,096 rows (256-token prompts x 2 / 4, 512-token prompts x 8) profiled with
# SHARPLIGHT_DELTA_OUT_BF16=1 / 0, alternated per round (odd rounds on first). usage: bench/results/s1253/rows.sh [rounds]
{
BB=bench/BatchBench/bin/Release/net11.0/BatchBench; M=${M:-$HOME/models/hf/Qwen3.8-27B-FP8}; O=bench/results/s1253/rows
for r in $(seq 1 ${1:-4}); do
  for shape in 256x2:512:512 256x4:1024:512 512x8:4096:1024; do
    IFS=: read mix batch ctx <<< "$shape"
    if [ $((r % 2)) = 1 ]; then V="1 0"; else V="0 1"; fi
    for v in $V; do
      SHARPLIGHT_DELTA_OUT_BF16=$v $BB "$M" --provider cuda --slots 64 --ctx $ctx --batch $batch --modes greedy --reps 10 --text \
        --mixed 0+$mix --profile 0 --profile-top 80 > $O/sl_${mix}_bf16$v\_r$r.txt 2>&1
      echo "$mix bf16=$v r$r: $(grep -m1 '^| 0 | ' $O/sl_${mix}_bf16$v\_r$r.txt)"
    done
  done
done
exit
}
