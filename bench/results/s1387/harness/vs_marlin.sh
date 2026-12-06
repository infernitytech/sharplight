#!/bin/bash
# main (base_*) vs MQN_ZINT (z_*) vs vLLM 0.33.0 Marlin at 2,048 rows, sustained, alternating, ROUNDS rounds -> stdout
cd "$(dirname "$0")"
PY=${PY:-$HOME/.venvs/vllm/bin/python}
declare -A KN=([gu]="5120 34816" [dn]="17408 5120" [in]="5120 16384" [o]="6144 5120" [qkv]="5120 14336")
for r in $(seq ${ROUNDS:-2}); do
  for s in gu dn in o qkv; do
    for v in base_ z_; do echo -n "round $r $v$s: "; NOCHECK=1 SUSN=${SUSN:-1000} ./bin/$v$s 2048 5 | tail -1; done
    echo -n "round $r marlin_$s: "; $PY marlin.py 2048 ${KN[$s]} ${SUSN:-1000} 2>/dev/null | tail -1
  done
done
