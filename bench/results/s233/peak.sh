#!/usr/bin/env bash
# peak.sh <name> <cli> args... : runs, samples the process's peak VRAM
name=$1; shift; R=${R:-$PWD}; p=0
SHARPLIGHT_LOAD_TIMING=1 "$@" > "$R/$name.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  u=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v q=$pid '$1==q{print $2}')
  [ -n "$u" ] && [ "$u" -gt "$p" ] && p=$u
  sleep .2
done
wait $pid; rc=$?
echo "$name rc $rc vram $p MiB | $(grep -aE '^prompt: [0-9]' $R/$name.log)"
