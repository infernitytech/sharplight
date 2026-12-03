#!/bin/bash
# #1238: Qwen3.8-27B-FP8 2,048-row prompt step (8 x 256) profiles, one-part delta rule (default) vs SHARPLIGHT_DELTA_CHUNK_PARTS=2, interleaved rounds.
# usage: [FROM=1] [VARIANTS="name:args ..." (commas in args = spaces)] bench/results/s1238/prof.sh [last round]   (repository root, GPU idle, BatchBench Release built)
{
BB=bench/BatchBench/bin/Release/net11.0/BatchBench; M=${M:-$HOME/models/hf/Qwen3.8-27B-FP8}; O=bench/results/s1238/prof
V=(default:"" parts2:"--toggle DELTA_CHUNK_PARTS=2")
[ -n "$VARIANTS" ] && read -ra V <<< "$VARIANTS"
for r in $(seq ${FROM:-1} ${1:-2}); do
  for v in "${V[@]}"; do
    n=${v%%:*}; t=${v#*:}; t=${t//,/ }
    $BB "$M" --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 \
      --profile 0 --profile-top 80 $t > $O/sl_prompt2048_${n}_r$r.txt 2>&1
    echo "$n r$r: $(grep -m1 '^| 0 | 2048' $O/sl_prompt2048_${n}_r$r.txt)"
  done
done
exit
}
