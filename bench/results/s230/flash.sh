#!/usr/bin/env bash
# --expert-decode was removed in #473: SPLIT=1 needs a build before it.
# Section 230: Qwen3.8-Flash-Next UD-IQ1_S (66 GB) with CPU offload, experts on disk, against llama.cpp (mmap), both in a cgroup with a
# host memory limit (page cache included), the model's page cache dropped before every run. The same 1695-token raw prompt, 2048 rows per
# pass, 64 greedy tokens. VRAM is the process's measured peak (nvidia-smi), reported per run: --gpu-mem does not cover all of it.
# BASE (a CLI of another build, e.g. main), SPLIT=1 also runs --expert-decode split, CAPS (host memory, default "16G 24G 48G infinity"), ROUNDS (2), GPU_MEM (--gpu-mem, 8), NCMOE (llama.cpp expert layers on the CPU, 30).
# Usage: flash.sh <first shard> <prompt file> <llama.cpp dir> [out dir]
set -u
M=$1; F=$2; L=$3; R=${4:-bench/results/s230/flash}; mkdir -p "$R"; P="$(cat "$F")"
THIS=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
drop() { for f in "$(dirname "$M")"/*.gguf; do dd of="$f" oflag=nocache conv=notrunc,fdatasync count=0 status=none; done; }
run() { # name, cap, command...
  local name=$1 cap=$2 p=0 u; shift 2
  drop
  systemd-run --user --scope -q -p MemoryMax="$cap" -p MemorySwapMax=0 timeout 280 "$@" > "$R/$name.log" 2>&1 &
  while kill -0 $! 2>/dev/null; do
    u=$(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader,nounits | awk -F, '/sharplight|llama/{s+=$1}END{print s+0}')
    [ "$u" -gt "$p" ] && p=$u; sleep .3
  done
  wait $!; local rc=$?
  echo "$name rc $rc vram $p MiB | $(grep -aE '^prompt: [0-9]' "$R/$name.log") $(grep -aE '^experts on disk' "$R/$name.log" | grep -o 'read [0-9.]* GB\|waited [0-9.]* s\|predicted [0-9]* reads, [0-9]* used' | tr '\n' ' ')$(grep -aE 'prompt eval time|  eval time' "$R/$name.log" | grep -o 'prompt eval time.*tokens (\|eval time.*runs\|[0-9.]* tokens per second' | tr '\n' ' ')"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for cap in ${CAPS:-16G 24G 48G infinity}; do
    if [ "${SHARPLIGHT:-1}" = 1 ]; then
      run r${round}_${cap}_sharplight_cpu "$cap" $THIS "$M" --provider cuda --cpu-offload --gpu-mem "${GPU_MEM:-8}" --ctx 4096 -p "$P" -n 64 --experts-on-disk
      [ "${SPLIT:-0}" = 1 ] && run r${round}_${cap}_sharplight_split "$cap" $THIS "$M" --provider cuda --cpu-offload --gpu-mem "${GPU_MEM:-8}" --ctx 4096 -p "$P" -n 64 --experts-on-disk --expert-decode split
    fi
    [ -n "${BASE:-}" ] && run r${round}_${cap}_base "$cap" $BASE "$M" --provider cuda --cpu-offload --gpu-mem "${GPU_MEM:-8}" --ctx 4096 -p "$P" -n 64 --experts-on-disk
    [ "${LLAMA:-1}" = 1 ] && LD_LIBRARY_PATH=$L run r${round}_${cap}_llama "$cap" $L/llama-completion -m "$M" -ngl 99 -ncmoe "${NCMOE:-30}" -c 4096 -f "$F" -n 64 --temp 0 -no-cnv -b 2048 -ub 2048
  done
done
