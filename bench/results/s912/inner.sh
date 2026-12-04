#!/usr/bin/env bash
# inner.sh <cli dir> <model> <log> <pressure GiB@s or ""> [args]: run.sh's part inside the scope (systemd-run would expand ${...} itself)
cli=$1 M=$2 log=$3 pressure=$4; shift 4
timeout 400 $cli/Sharplight.Cli $M --provider cuda --cpu-offload --gpu-mem ${GPU_MEM:-17.6} --ctx 4096 -p "$(cat $PROMPT)" -n ${NT:-16} --experts-on-disk "$@" > $log 2>&1 &
c=$!
if [ -n "$pressure" ]; then
  python3 -I "$(dirname "$0")/pressure.py" ${pressure%@*} ${pressure#*@} $c $log &
fi
if [ -n "$DROP" ]; then
  python3 -I "$(dirname "$0")/drop.py" $log "$DROP" $c &
fi
wait $c
