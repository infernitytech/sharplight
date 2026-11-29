#!/usr/bin/env bash
# Section 156: automatic read depth / prediction ranks (ExpertReadTuning) against the fixed defaults and section 151's hand choice, on
# emulated drives (SHARPLIGHT_EXPERT_READ_LATENCY_US / _LIMIT_MBPS, thread reader) and the plain NVMe, CPU.
# PROV="--provider cuda" runs the dense part on CUDA (split decode, host memory ~3 GB smaller; texts not reproducible, section 151.4).
# BATCH (default 64) fixes the rows per pass: the automatic 2048 needs ~12 GB host memory for this model.
# DRIVES picks the drives (default "lat5000 lat2000 lim1000 nvme"), RANKS8=1 adds automatic depth with all 8 ranks.
# Usage: auto.sh <model.gguf> [out dir] [cache] [tokens]
set -u
M=$1; R=${2:-bench/results/s156}; C=${3:-1.3G}; N=${4:-64}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
P="Write a detailed essay about the history of the Roman Empire, its rise, its emperors, and its fall."
run() { # name, env...
  local name=$1; shift
  env "$@" nice -n 5 "$CLI" "$M" ${PROV:---cpu} --cpu-offload --gpu-mem 6 --experts-on-disk --expert-cache "$C" --ctx 4096 --batch ${BATCH:-64} --chat -p "$P" -n "$N" > "$R/$name.log" 2>&1
  echo "$name $(grep -E '^prompt:' "$R/$name.log" | sed 's/.*generated/generated/') | $(grep -E '^experts on disk' "$R/$name.log" | grep -o '^experts on disk ([^)]*)\|[0-9]* misses\|read [0-9.]* GB\|waited [0-9.]* s' | tr '\n' ' ')"
}
DRIVES=${DRIVES:-lat5000 lat2000 lim1000 nvme}
for d in $DRIVES; do
  case $d in
    lat*) e=SHARPLIGHT_EXPERT_READ_LATENCY_US=${d#lat} ;;
    lim*) e=SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=${d#lim} ;;
    *) e=X=1 ;;
  esac
  run ${d}_fixed $e SHARPLIGHT_EXPERT_READ_AUTO=0
  run ${d}_auto $e
  [ "$d" != nvme ] && run ${d}_d32_r8 $e SHARPLIGHT_EXPERT_READ_DEPTH=32 SHARPLIGHT_EXPERT_PREDICT_RANKS=8
  [ -n "${RANKS8:-}" ] && run ${d}_auto_r8 $e SHARPLIGHT_EXPERT_PREDICT_RANKS=8
done
true
