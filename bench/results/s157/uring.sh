#!/usr/bin/env bash
# Section 157: the io_uring reader widened by the automatic read depth (ExpertReadTuning; the ring has room for 64 reads, the reads in flight
# are capped in software) on drives with an emulated latency per read (SHARPLIGHT_EXPERT_READ_LATENCY_US with SHARPLIGHT_EXPERT_READER=io_uring:
# a kernel timeout linked ahead of every read) and the plain NVMe, against the fixed qd32 and the thread reader, CPU.
# BATCH (default 64) fixes the rows per pass: the automatic 2048 needs ~12 GB host memory for this model.
# DRIVES picks the drives (default "lat5000 lat2000 nvme"), THREADS=1 adds the thread reader with the automatic depth.
# Usage: uring.sh <model.gguf> [out dir] [cache] [tokens]
set -u
M=$1; R=${2:-bench/results/s157}; C=${3:-1.3G}; N=${4:-128}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
P="Write a detailed essay about the history of the Roman Empire, its rise, its emperors, and its fall."
run() { # name, env...
  local name=$1; shift
  env "$@" nice -n 5 "$CLI" "$M" --cpu --cpu-offload --gpu-mem 6 --experts-on-disk --expert-cache "$C" --ctx 4096 --batch ${BATCH:-64} --chat -p "$P" -n "$N" > "$R/$name.log" 2>&1
  echo "$name $(grep -E '^prompt:' "$R/$name.log" | sed 's/.*generated/generated/') | $(grep -E '^experts on disk' "$R/$name.log" | grep -o '^experts on disk ([^)]*)\|[0-9]* misses\|read [0-9.]* GB\|waited [0-9.]* s' | tr '\n' ' ')"
}
for d in ${DRIVES:-lat5000 lat2000 nvme}; do
  case $d in
    lat*) e=SHARPLIGHT_EXPERT_READ_LATENCY_US=${d#lat} ;;
    *) e=X=1 ;;
  esac
  run ${d}_uring_fixed $e SHARPLIGHT_EXPERT_READER=io_uring SHARPLIGHT_EXPERT_READ_AUTO=0
  run ${d}_uring_auto $e SHARPLIGHT_EXPERT_READER=io_uring
  [ -n "${THREADS:-}" ] && run ${d}_threads_auto $e SHARPLIGHT_EXPERT_READER=threads
done
true
