#!/bin/bash
# benchmarks §287 (#517): BatchBench step times on Vulkan per SHARPLIGHT_ALIGNED_LOADS family against none, one build, arm order rotated per round.
# From the repository root after building bench/BatchBench. Pin the GPU with VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json (device indices are not stable).
# usage: ROUNDS=3 ARMS="off MV KQ SK MQ ATT" (NEW: the default of the build) ab.sh <out dir> "<label>:<model>:<extra args>" ...
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
OUT=$1; shift
ARMS=${ARMS:-off MV KQ SK MQ ATT}
mkdir -p $OUT
for spec in "$@"; do
  IFS=: read -r label model extra <<< "$spec"
  # round 0 compiles every arm's kernels, not counted
  for r in $(seq 0 ${ROUNDS:-3}); do
    read -ra a <<< "$ARMS"; n=${#a[@]}
    for i in $(seq 0 $((n - 1))); do
      v=${a[$(((i + r) % n))]}
      t=""; [ $v = off ] && t="--toggle SHARPLIGHT_ALIGNED_LOADS=0"; [ $v = off -o $v = NEW ] || t="--toggle SHARPLIGHT_ALIGNED_LOADS=${v//+/,}"
      reps=${REPS:-40}; [ $r = 0 ] && reps=2
      f=$OUT/$label-$v-r$r.txt
      [ $r = 0 ] && f=/dev/null
      $BB $model --slots ${SLOTS:-64} --ctx ${CTX:-1024} --depth ${DEPTH:-256} --modes greedy --sizes ${SIZES:-1,2,3,4,5,8,16,32,64} --reps $reps --provider vulkan $extra $t > $f 2>&1 || echo "FAIL $label $v r$r"
    done
  done
done
