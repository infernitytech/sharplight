#!/bin/bash
# #2443: Qwen3.8-27B-AWQ-INT4 BatchBench A/B of the GDN out projections before / after #2442, interleaved.
# before = BatchBench built against engine main with Qwen35HfMapping.ReorderCols' pre-#2442 `new WeightInfo { ... }` (out_proj q4z_g32,
# no IntegerZero), after = engine main (out_proj q4z_g32c + MQN_ZINT). Both from sharplight-server main with -p:SharplightSource=local.
# usage: BEFORE=<BatchBench> AFTER=<BatchBench> ab.sh <rounds>   (run from the repository root, GPU idle)
{
M=$HOME/models/s1292/Qwen3.8-27B-AWQ-INT4; O=${OUT:-bench/results/s2443/ab}; mkdir -p $O
BEFORE=${BEFORE:?}; AFTER=${AFTER:?}
for i in $(seq ${1:-3}); do
  order="before after"; [ $((i % 2)) = 0 ] && order="after before"
  for v in $order; do bb=$AFTER; [ $v = before ] && bb=$BEFORE
    echo "$(date +%T) $v $i" >> $O/order.txt
    nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader > $O/${v}_r$i.txt
    $bb "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 16,64 --modes greedy --reps 30 --text >> $O/${v}_r$i.txt 2>&1
    for R in 16 64; do
      $bb "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $R --modes greedy --reps 20 --text --profile $R --profile-mode greedy \
        --profile-top 80 > $O/${v}_prof${R}_r$i.txt 2>&1
    done
    echo "$v $i: $(grep -E '^\| (16|64) ' $O/${v}_r$i.txt | tr '\n' ' ')"
  done
done
exit
}
