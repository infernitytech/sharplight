#!/bin/bash
# ab.sh ROUNDS PROVIDER MODEL... : control (#284's lowering reverted) and main alternating
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json
BASE=${BASE:?} NEW=${NEW:?}
rounds=$1 prov=$2; shift 2
for m in "$@"; do for r in $(seq $rounds); do for v in base new; do
 d=$BASE; [ $v = new ] && d=$NEW
 echo "== $prov $(basename $m) r$r $v load $(cut -d' ' -f1 /proc/loadavg)"
 $d/BatchBench $m --slots 1 --sizes 1 --modes greedy --reps 200 --warmup 30 --provider $prov 2>&1 | tail -4
done; done; done
