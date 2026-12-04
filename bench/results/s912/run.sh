#!/usr/bin/env bash
# run.sh <name> <cap> <cli dir> [args]: s317's fault.sh run (page cache of the model dropped, cgroup cap, --gpu-mem 17.6, experts on disk) with
# PRESSURE=<GiB>@<s>: a second process in the same scope that maps and touches <GiB> of anonymous memory <s> seconds after the
# launch (it holds it until the CLI exits). Samples the process's major faults and the scope's memory.stat every 100 ms into
# <name>.samples; prints prompt, major faults and workingset_refault_file / pgmajfault of the scope.
name=$1 cap=$2 cli=$3; shift 3; D=~/models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S
M=$D/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf; here=$(cd "$(dirname "$0")" && pwd)
for f in $D/*.gguf; do dd of=$f oflag=nocache conv=notrunc,fdatasync count=0 status=none; done
systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 bash -c '
  cli=$1 M=$2 log=$3 pressure=$4; shift 4
  timeout 400 $cli/Sharplight.Cli $M --provider cuda --cpu-offload --gpu-mem ${GPU_MEM:-17.6} --ctx 4096 -p "$(cat ${PROMPT})" -n ${NT:-16} --experts-on-disk "$@" > $log 2>&1 &
  c=$!
  if [ -n "$pressure" ]; then gib=${pressure%@*} at=${pressure#*@}
    python3 -I -c "import mmap,time,sys,os; time.sleep(float(sys.argv[2])); m=mmap.mmap(-1,int(float(sys.argv[1])*2**30)); [m.__setitem__(slice(i,i+1),b\"x\") for i in range(0,len(m),4096)]; print(\"pressure on\",flush=True); 
while os.path.exists(\"/proc/%s\"%sys.argv[3]): time.sleep(0.1)" $gib $at $c &
  fi
  wait $c' _ $cli $M $name.log "$PRESSURE" "$@" &
sp=$!; sleep 0.5; pid=$(pgrep -f "Sharplight.Cli $M" | head -1)
cg=/sys/fs/cgroup$(grep "^0::" /proc/$pid/cgroup | cut -d: -f3); t0=$(date +%s.%N)
while kill -0 $sp 2>/dev/null; do
  mf=$(awk '{print $12}' /proc/$pid/stat 2>/dev/null); [ -n "$mf" ] && last=$mf
  st=$(awk '/^(file|anon|workingset_refault_file|pgmajfault|pgscan|pgsteal|file_mapped|active_file|inactive_file) /{printf "%s=%s ", $1, $2}' $cg/memory.stat 2>/dev/null)
  [ -n "$st" ] && lst=$st
  echo "$(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) majflt=$mf $st"; sleep 0.1
done > $name.samples
wait $sp
echo "$name | $(grep -aE '^prompt: [0-9]' $name.log | cut -c1-40) | majflt $last | $(echo $lst | grep -o 'workingset_refault_file=[0-9]*\|pgmajfault=[0-9]*' | tr '\n' ' ')"
