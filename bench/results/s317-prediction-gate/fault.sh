#!/usr/bin/env bash
# fault.sh <name> <cap> <cli> args...: run.sh's run with a sampler: every 100 ms the process's major faults and the scope cgroup's memory.stat
# (file, anon, workingset_refault_file, pgmajfault, pgscan, pgsteal) into <name>.samples
name=$1 cap=$2; shift 2; D=~/models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S
M=$D/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf; cli=$1; shift
for f in $D/*.gguf; do dd of=$f oflag=nocache conv=notrunc,fdatasync count=0 status=none; done
systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 timeout 400 $cli/Sharplight.Cli $M --provider cuda --cpu-offload --gpu-mem ${GPU_MEM:-17.6} --ctx 4096 -p "$(cat ${PROMPT:-$HOME/scratch/i471/p.txt})" -n ${NT:-64} --experts-on-disk "$@" > $name.log 2>&1 &
sp=$!; sleep 0.5; pid=$(pgrep -P $sp | head -1)
cg=/sys/fs/cgroup$(grep "^0::" /proc/$pid/cgroup | cut -d: -f3); t0=$(date +%s.%N)
while kill -0 $sp 2>/dev/null; do
  mf=$(awk '{print $12}' /proc/$pid/stat 2>/dev/null)
  st=$(awk '/^(file|anon|workingset_refault_file|pgmajfault|pgscan|pgsteal|file_mapped|active_file|inactive_file) /{printf "%s=%s ", $1, $2}' $cg/memory.stat 2>/dev/null)
  echo "$(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) majflt=$mf $st"; sleep 0.1
done > $name.samples
wait $sp
echo "$name | $(grep -aE '^prompt: [0-9]' $name.log) | $(tail -1 $name.samples | cut -c1-200)"
