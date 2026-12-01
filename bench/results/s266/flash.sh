#!/usr/bin/env bash
# Section 266: Qwen3.8-Flash-Next UD-IQ1_S with CPU offload, experts on disk where they do not fit, against main and llama.cpp (mmap), in a cgroup
# with a host memory limit (page cache included), the model's page cache dropped before every run. 64 greedy tokens, 2048 rows per pass.
# Per run: prompt, decode, process wall time, peak VRAM (nvidia-smi), the store's counters and the load average at the start.
# nopred: this build with SHARPLIGHT_EXPERT_PREDICT=0 (only where the experts are on disk).
# Env: CAPS ("16G 24G 48G infinity"), ROUNDS (2), GPU_MEM (17.6), NCMOE (30).
# Usage: flash.sh <first shard> <prompt file> <llama.cpp dir> <main's CLI> <this CLI> <out dir>
set -u
M=$1; F=$2; L=$3; BASE=$4; NEW=$5; R=$6; mkdir -p "$R"; P="$(cat "$F")"
drop() { for f in "$(dirname "$M")"/*.gguf; do dd of="$f" oflag=nocache conv=notrunc,fdatasync count=0 status=none; done; }
run() { # name, cap, command...
  local name=$1 cap=$2 p=0 u s load; shift 2; drop; load=$(cut -d' ' -f1 /proc/loadavg); s=$(date +%s.%N)
  systemd-run --user --scope -q -p MemoryMax="$cap" -p MemorySwapMax=0 timeout 280 "$@" > "$R/$name.log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    u=$(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader,nounits | awk -F, '/sharplight|llama-comp/{s+=$1}END{print s+0}'); [ "$u" -gt "$p" ] && p=$u; sleep .3
  done
  wait $pid; local rc=$?
  echo "$name rc $rc wall $(echo "$(date +%s.%N) - $s" | bc | cut -c1-5) s vram $p MiB load $load | $(grep -aE '^prompt: [0-9]' "$R/$name.log") $(grep -aE '^experts on disk' "$R/$name.log" | grep -o 'read [0-9.]* GB\|waited [0-9.]* s\|predicted [0-9]* reads, [0-9]* used' | tr '\n' ' ')$(grep -aE 'prompt eval time|  eval time' "$R/$name.log" | grep -o 'prompt eval time.*tokens (\|eval time.*runs\|[0-9.]* tokens per second' | tr '\n' ' ')"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for cap in ${CAPS:-16G 24G 48G infinity}; do
    for v in base new nopred; do
      cli=$BASE; [ $v = base ] || cli=$NEW; [ $v = nopred ] && export SHARPLIGHT_EXPERT_PREDICT=0 || unset SHARPLIGHT_EXPERT_PREDICT
      [ $v = nopred ] && [ "${cap%G}" != 16 ] && [ "${cap%G}" != 24 ] && continue
      run r${round}_${cap}_$v "$cap" "$cli" "$M" --provider cuda --cpu-offload --gpu-mem "${GPU_MEM:-17.6}" --ctx 4096 -p "$P" -n 64 --experts-on-disk
    done
    LD_LIBRARY_PATH=$L run r${round}_${cap}_llama "$cap" "$L/llama-completion" -m "$M" -ngl 99 -ncmoe "${NCMOE:-30}" -c 4096 -f "$F" -n 64 --temp 0 -no-cnv -b 2048 -ub 2048
  done
done
