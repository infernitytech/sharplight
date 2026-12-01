#!/usr/bin/env bash
# run.sh <name> <cap> <cli> args... : drops the model's page cache, runs under a memory cap, prints prompt/decode, peak VRAM, major faults
name=$1 cap=$2; shift 2; D=~/models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S
M=$D/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf; cli=$1; shift
[ "${WARM:-0}" = 1 ] || for f in $D/*.gguf; do dd of=$f oflag=nocache conv=notrunc,fdatasync count=0 status=none; done
systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 timeout 280 /usr/bin/time -f "time %e s, major faults %F" $cli $M --provider cuda --cpu-offload --ctx 4096 -n ${NT:-64} --experts-on-disk "$@" > $name.log 2>&1
echo "$name rc $? | $(grep -aE '^prompt: [0-9]' $name.log) | $(grep -aE '^experts on disk' $name.log | tail -1) | $(grep -a 'major faults' $name.log) | $(grep -a '^slot 0' $name.log)"
