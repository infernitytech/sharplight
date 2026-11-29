#!/usr/bin/env bash
# Section 163: CUDA prefill of the layers whose experts are on disk, streamed from the expert cache's slots (--expert-prefill gpu, the
# default) against round 13's CPU prefill of those layers (--expert-prefill cpu), at caches below and above one layer's experts, on the
# plain drive and with an emulated bandwidth limit (SHARPLIGHT_EXPERT_READ_LIMIT_MBPS, thread reader). The last-token logits of each cache
# are compared with resident experts on the same placement (--cpu-offload --gpu-mem 6, 2048 rows per pass).
# CACHES (default "0.6G 4G"), DRIVES (default "nvme"; mbpsNNNN = NNNN MB/s), ROUNDS (default 2), LOGITS=0 skips the logits.
# Usage: gpu.sh <model.gguf> <prompt file> [out dir]
set -u
M=$1; P="$(cat "$2")"; R=${3:-bench/results/s163/run1}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--provider cuda --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P")
summary() { # log
  echo "$(grep -E '^prompt:' "$1") | $(grep -E '^experts on disk' "$1" | grep -o '[0-9]* misses\|read [0-9.]* GB\|waited [0-9.]* s' | tr '\n' ' ')"
}
run() { # name, cache, prefill, env...
  local name=$1 c=$2 p=$3; shift 3
  env "$@" nice -n 5 "$CLI" "$M" "${base[@]}" -n 64 --experts-on-disk --expert-cache "$c" --expert-prefill "$p" > "$R/$name.log" 2>&1
  echo "$name $(summary "$R/$name.log")"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for d in ${DRIVES:-nvme}; do
    case $d in
      mbps*) e=SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=${d#mbps} ;;
      *) e=X=1 ;;
    esac
    for c in ${CACHES:-0.6G 4G}; do
      run r${round}_${d}_${c}_cpu "$c" cpu $e
      run r${round}_${d}_${c}_gpu "$c" gpu $e
    done
  done
done
[ "${LOGITS:-1}" = 0 ] && exit 0
for c in ${CACHES:-0.6G 4G}; do
  nice -n 5 "$CLI" "$M" "${base[@]}" --experts-on-disk --expert-cache "$c" --logits "$R/logits_${c}.bin" > "$R/logits_${c}.log" 2>&1
done
[ -f "$R/logits_resident.bin" ] || nice -n 5 "$CLI" "$M" "${base[@]}" --batch 2048 --logits "$R/logits_resident.bin" > "$R/logits_resident.log" 2>&1
for c in ${CACHES:-0.6G 4G}; do
  cmp -s "$R/logits_${c}.bin" "$R/logits_resident.bin" && echo "logits $c: identical to resident experts" || echo "logits $c: DIFFER from resident experts"
done
sha256sum "$R"/logits_*.bin > "$R/logits.sha256"
