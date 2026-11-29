#!/usr/bin/env bash
# Section 160: first-chunk prediction for chunked prompt passes (caches of a few layers' experts: a 2048-row pass selects more experts than a
# quarter of a pool), CPU, against SHARPLIGHT_EXPERT_PREDICT_CHUNKS=0 (round 12: chunked passes predict nothing), on the plain drive and on
# drives with an emulated bandwidth limit (SHARPLIGHT_EXPERT_READ_LIMIT_MBPS, thread reader). The last-token logits of each cache are
# compared with resident experts at the same rows per pass (2048).
# CACHES (default "0.6G 1G"), DRIVES (default "nvme mbps1500"; latNNNN = NNNN µs per read), ROUNDS (default 2), LOGITS=0 skips the logits.
# Usage: chunks.sh <model.gguf> <prompt file> [out dir]
set -u
M=$1; P="$(cat "$2")"; R=${3:-bench/results/s160/run1}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--cpu --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P")
summary() { # log
  echo "$(grep -E '^prompt:' "$1" | sed 's/ | generated.*//') | $(grep -E '^experts on disk' "$1" | grep -o '[0-9]* misses\|read [0-9.]* GB\|waited [0-9.]* s\|predicted [0-9]* reads, [0-9]* used\|[0-9]* of [0-9]* predictions for a first chunk' | tr '\n' ' ')"
}
run() { # name, cache, env...
  local name=$1 c=$2; shift 2
  env "$@" nice -n 5 "$CLI" "$M" "${base[@]}" -n 8 --experts-on-disk --expert-cache "$c" > "$R/$name.log" 2>&1
  echo "$name $(summary "$R/$name.log")"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for d in ${DRIVES:-nvme mbps1500}; do
    case $d in
      mbps*) e=SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=${d#mbps} ;;
      lat*) e=SHARPLIGHT_EXPERT_READ_LATENCY_US=${d#lat} ;;
      *) e=X=1 ;;
    esac
    for c in ${CACHES:-0.6G 1G}; do
      run r${round}_${d}_${c}_chunks0 "$c" $e SHARPLIGHT_EXPERT_PREDICT_CHUNKS=0
      run r${round}_${d}_${c}_chunks1 "$c" $e
    done
  done
done
[ "${LOGITS:-1}" = 0 ] && exit 0
for c in ${CACHES:-0.6G 1G}; do
  nice -n 5 "$CLI" "$M" "${base[@]}" --experts-on-disk --expert-cache "$c" --logits "$R/logits_${c}.bin" > "$R/logits_${c}.log" 2>&1
done
[ -f "$R/logits_resident.bin" ] || nice -n 5 "$CLI" "$M" "${base[@]}" --batch 2048 --logits "$R/logits_resident.bin" > "$R/logits_resident.log" 2>&1
for c in ${CACHES:-0.6G 1G}; do
  cmp -s "$R/logits_${c}.bin" "$R/logits_resident.bin" && echo "logits $c: identical to resident experts" || echo "logits $c: DIFFER from resident experts"
done
