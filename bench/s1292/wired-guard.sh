#!/bin/bash
# Wired-memory guard for the 16 GB Mac mini (#1294): SIGKILLs the benchmark engines when wired memory passes a limit.
# Five #1294 attempts ended in kernel watchdog panics with ~15.9 of 16 GB wired while sharplight loaded gemma-4-E4B-it-Q8_0.gguf
# (panic-full: memoryPages.wired 977k x 16 KiB). Cause: the Metal prefault lock (#1307); run.sh now sets SHARPLIGHT_MTL_PREFAULT_LOCK=0. The
# guard did not catch the fifth (one jump past 14 GB faster than the 0.1 s poll); it remains a log of the peaks. Run it in the background:
#   bench/s1292/wired-guard.sh &      env: WIRED_LIMIT_MB (14000), GUARD_LOG (/tmp/wired-guard.log)
LIMIT_MB=${WIRED_LIMIT_MB:-14000}; LOG=${GUARD_LOG:-/tmp/wired-guard.log}
PAGE=$(sysctl -n hw.pagesize); peak=0
while :; do
  w=$(vm_stat | awk '/wired down/ {gsub("\\.","",$4); print $4}')
  mb=$((w * PAGE / 1048576))
  if [ "$mb" -gt "$peak" ]; then peak=$mb; echo "$(date +%T) wired peak ${mb} MB" >> "$LOG"; fi
  if [ "$mb" -gt "$LIMIT_MB" ]; then
    echo "$(date +%T) wired ${mb} MB > ${LIMIT_MB} MB: killing $(pgrep -l -x 'sharplight|llama-bench|llama-perplexity' | tr '\n' ' ') $(pgrep -lf 's1251_vllm.py' | tr '\n' ' ')" >> "$LOG"
    pkill -9 -x sharplight; pkill -9 -x llama-bench; pkill -9 -x llama-perplexity; pkill -9 -f s1251_vllm.py
    sleep 2
  fi
  sleep 0.1
done
