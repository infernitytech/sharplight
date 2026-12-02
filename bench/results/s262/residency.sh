#!/bin/zsh
# #262: SHARPLIGHT_MTL_RESIDENCY_SET=0 (useResources per encoder) against the default residency sets (#243), order rotated per round.
source "${ENV_SH:-../s297/env.sh}"
ROUNDS=${ROUNDS:-3}
for r in $(seq $ROUNDS); do
  for name in G12 L8; do
    m=${(P)name}; extra=()
    [[ $name == G12 ]] && extra=(--ctx 8192 --kv-type q8_0)
    order=(1 0); (( r % 2 == 0 )) && order=(0 1)
    for rs in $order; do
      echo "=== $name residency=$rs round $r load $(sysctl -n vm.loadavg)"
      s=$(python3 -c 'import time;print(time.time())')
      SHARPLIGHT_MTL_RESIDENCY_SET=$rs sl $m --provider metal $extra --bench 512 2>&1 | grep -E "^prefill"
      e=$(python3 -c 'import time;print(time.time())')
      echo "process wall $(python3 -c "print(round($e-$s,1))") s"
    done
  done
done
