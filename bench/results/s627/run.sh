#!/bin/bash
# benchmarks #627: BatchBench on Vulkan per SHARPLIGHT_ALIGNED_LOADS arm (RTX 4090), decode steps and a 512-row prompt step, each with
# --profile (per-kernel GPU times), one build, arm order rotated per round (round 0 compiles and is not kept).
# From the repository root after building bench/BatchBench. Pins the NVIDIA ICD; SHARPLIGHT_VK_DEVICES = the session's GPU (check `device:`).
# usage: ROUNDS=3 ARMS="MV+MQ MV+MQ+CV NEW" run.sh <out dir> "<label>:<model>:<slots>:<decode sizes or ->:<extra args>" ...
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-1}
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
OUT=$1; shift
ARMS=${ARMS:-MV+MQ MV+MQ+CV NEW}
mkdir -p $OUT
for spec in "$@"; do
  IFS=: read -r label model slots sizes extra <<< "$spec"
  for r in $(seq 0 ${ROUNDS:-3}); do
    read -ra a <<< "$ARMS"; n=${#a[@]}
    for i in $(seq 0 $((n - 1))); do
      v=${a[$(((i + r) % n))]}
      t=""; [ $v = off ] && t="--toggle SHARPLIGHT_ALIGNED_LOADS=0"; [ $v = off -o $v = NEW ] || t="--toggle SHARPLIGHT_ALIGNED_LOADS=${v//+/,}"
      reps=${REPS:-30}; [ $r = 0 ] && reps=2
      fd=$OUT/$label-$v-r$r-decode.txt fp=$OUT/$label-$v-r$r-prompt.txt; [ $r = 0 ] && fd=/dev/null fp=/dev/null
      if [ "$sizes" != - ]; then
        $BB $model --slots $slots --ctx 1024 --depth 256 --modes greedy --sizes $sizes --profile $sizes --profile-mode greedy --profile-top 40 --reps $reps \
          --provider vulkan $extra $t > $fd 2>&1 || echo "FAIL $label $v r$r decode"
      fi
      $BB $model --slots 4 --ctx 1024 --modes greedy --mixed 0+512 --profile 0 --profile-top 60 --reps $reps \
        --provider vulkan $extra $t > $fp 2>&1 || echo "FAIL $label $v r$r prompt"
    done
  done
done
