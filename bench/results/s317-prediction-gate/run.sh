#!/usr/bin/env bash
# run.sh <name> <cap> <cli> args... : drops the model's page cache, runs under a memory cap (flash.sh's settings), prints prompt/decode and the store's line
name=$1 cap=$2; shift 2; D=~/models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S
M=$D/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf; cli=$1; shift
[ "${WARM:-0}" = 1 ] || for f in $D/*.gguf; do dd of=$f oflag=nocache conv=notrunc,fdatasync count=0 status=none; done
load=$(cut -d' ' -f1 /proc/loadavg)
systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 timeout 400 /usr/bin/time -f "time %e s, major faults %F" $cli/Sharplight.Cli $M --provider cuda --cpu-offload --gpu-mem ${GPU_MEM:-17.6} --ctx 4096 -p "$(cat ${PROMPT:-$HOME/scratch/i471/p.txt})" -n ${NT:-192} --experts-on-disk "$@" > $name.log 2>&1
echo "$name rc $? load $load | $(grep -aE '^prompt: [0-9]' $name.log) | $(grep -aE '^experts on disk' $name.log | tail -1 | grep -o 'misses.*\|waited [0-9.]* s\|predicted.*' | tr '\n' ' ') | $(grep -a 'major faults' $name.log)"
