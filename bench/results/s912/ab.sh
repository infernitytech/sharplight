#!/usr/bin/env bash
# ab.sh <prefix> <rounds> <cap> <pressure or ""> <var> <values...>: interleaved runs, one summary line each
pre=$1 rounds=$2 cap=$3 pr=$4 var=$5; shift 5
export PROMPT=$(cd "$(dirname "$0")" && pwd)/prompt.txt
R=$(cd "$(dirname "$0")" && pwd)/run.sh
for i in $(seq 1 $rounds); do for v in "$@"; do n=${pre}${i}_$v
  env $var=$v SHARPLIGHT_TABLE_READ_AHEAD_TRACE=${TRACE:-1} PRESSURE=$pr $R $n $cap ${CLI:?CLI=<cli dir>} >/dev/null 2>&1
  echo "$n | $(grep -aoE '^prompt: [0-9]+ tok in [0-9]+ ms' $n.log) | $(tail -1 $n.samples | grep -o 'majflt=[0-9]*') | missing $(grep -a 'rows not in the page cache when read' $n.log | awk '{m+=$3} END {print m+0}') | requeued $(grep -a 'rows queued again' $n.log | awk '{m+=$3} END {print m+0}')"
done; done
