#!/usr/bin/env bash
# #1102: DeepSeek-V3.1 Q4_K_M (405 GB) with experts on disk on CUDA — what the automatic tuning picks (read depth, all ranks,
# rows per pass) on the real drive and on emulated slow drives, against forced choices. No new environment variables:
# SHARPLIGHT_EXPERT_READER / _READ_LIMIT_MBPS / _READ_LATENCY_US (emulation), _READ_DEPTH / _PREDICT_RANKS (forced), --batch.
# Usage: ds.sh <DeepSeek-V3.1-Q4_K_M-00001-of-00009.gguf> <long prompt file> [out dir] [run names...]
# CACHE (default 24G) pins the expert cache so that runs compare; run "auto" once without it.
set -u
M=$1; LONG="$(cat "$2")"; R=${3:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/ds}; shift 3 || shift $#
mkdir -p "$R"
CLI=${CLI:-samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
CACHE=${CACHE:-24G}
SHORT="The capital of France is"
base=(--provider cuda --cpu-offload --experts-on-disk --ctx 4096 --expert-cache "$CACHE" ${EXTRA:-})

run() { # run <name> <env assignments...> -- <args...>
  local name=$1; shift; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  printf "== %s: %s %.300s\n" "$name" "${envs[*]-}" "$*" | tee "$R/$name.log"
  local t0=$(date +%s)
  env SHARPLIGHT_LOAD_TIMING=1 ${envs[@]+"${envs[@]}"} "$CLI" "$M" "$@" >> "$R/$name.log" 2>&1
  echo "rc=$? wall=$(( $(date +%s) - t0 )) s" >> "$R/$name.log"
  grep -aE "Rows per forward|Experts on disk: [0-9]|^prompt:|^experts on disk \(|^rc=" "$R/$name.log" | cut -c1-700
}

slow() { echo SHARPLIGHT_EXPERT_READER=io_uring SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=$1 ${2:+SHARPLIGHT_EXPERT_READ_LATENCY_US=$2}; }

declare -A RUNS
# automatic cache (what the store sizes from free host memory), short prompt
RUNS[auto]="-- --provider cuda --cpu-offload --experts-on-disk --ctx 4096 -p \"$SHORT\" -n 32"
# rows per pass, real drive, 1705-token prompt
RUNS[p2048]="SHARPLIGHT_EXPERT_TRACE=$R/trace_p2048.txt -- ${base[*]} --chat -p LONG -n 32"
RUNS[p1024]="-- ${base[*]} --batch 1024 --chat -p LONG -n 8"
RUNS[p512]="-- ${base[*]} --batch 512 --chat -p LONG -n 8"
# decode, real drive: automatic against forced depth / ranks
RUNS[d_auto]="SHARPLIGHT_EXPERT_TRACE=$R/trace_d_auto.txt -- ${base[*]} -p \"$SHORT\" -n 64"
RUNS[d_depth8]="SHARPLIGHT_EXPERT_READ_DEPTH=8 -- ${base[*]} -p \"$SHORT\" -n 64"
RUNS[d_depth64]="SHARPLIGHT_EXPERT_READ_DEPTH=64 -- ${base[*]} -p \"$SHORT\" -n 64"
RUNS[d_ranks8]="SHARPLIGHT_EXPERT_TRACE=$R/trace_d_ranks8.txt SHARPLIGHT_EXPERT_PREDICT_RANKS=8 -- ${base[*]} -p \"$SHORT\" -n 64"
RUNS[d_ranks3]="SHARPLIGHT_EXPERT_PREDICT_RANKS=3 -- ${base[*]} -p \"$SHORT\" -n 64"
# emulated drives: 3000 MB/s, 1500 MB/s, 1500 MB/s + 2 ms per read (a network volume)
for d in "3000" "1500" "1500:2000"; do
  bw=${d%%:*}; lat=""; [ "$d" != "$bw" ] && lat=${d#*:}; tag=s$bw${lat:+l$lat}
  RUNS[${tag}_auto]="$(slow $bw $lat) -- ${base[*]} -p \"$SHORT\" -n 48"
  RUNS[${tag}_ranks8]="$(slow $bw $lat) SHARPLIGHT_EXPERT_PREDICT_RANKS=8 -- ${base[*]} -p \"$SHORT\" -n 48"
  RUNS[${tag}_ranks5]="$(slow $bw $lat) SHARPLIGHT_EXPERT_PREDICT_RANKS=5 -- ${base[*]} -p \"$SHORT\" -n 48"
  RUNS[${tag}_depth8]="$(slow $bw $lat) SHARPLIGHT_EXPERT_READ_DEPTH=8 -- ${base[*]} -p \"$SHORT\" -n 48"
  RUNS[${tag}_depth64]="$(slow $bw $lat) SHARPLIGHT_EXPERT_READ_DEPTH=64 -- ${base[*]} -p \"$SHORT\" -n 48"
done
RUNS[s3000_p2048]="$(slow 3000) -- ${base[*]} --chat -p LONG -n 4"
RUNS[s3000_p512]="$(slow 3000) -- ${base[*]} --batch 512 --chat -p LONG -n 4"

ORDER=(auto p2048 p512 p1024 d_auto d_depth8 d_depth64 d_ranks8 d_ranks3
       s3000_auto s3000_ranks8 s3000_depth8 s1500_auto s1500_ranks8 s1500l2000_auto s1500l2000_ranks8 s1500l2000_ranks5 s1500l2000_depth8 s1500l2000_depth64
       s3000_p2048 s3000_p512)
[ $# -gt 0 ] && ORDER=("$@")
for name in "${ORDER[@]}"; do
  spec=${RUNS[$name]}
  eval "set -- $spec"
  args=(); for a in "$@"; do [ "$a" = LONG ] && args+=("$LONG") || args+=("$a"); done
  run "$name" "${args[@]}"
done
