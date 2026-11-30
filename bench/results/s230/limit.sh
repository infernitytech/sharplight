#!/usr/bin/env bash
# Section 230: CUDA prefill with experts on disk under an emulated bandwidth limit, the thread reader's emulation against the ring's
# (SHARPLIGHT_EXPERT_READER=io_uring with SHARPLIGHT_EXPERT_READ_LIMIT_MBPS), and the plain drive. Prompt runs generate one token; LOGITS
# compares the last-token logits with resident experts on the same placement.
# LIMITS (default "6000 3000 1500"), CACHES (default "0.6G 4G"), ROUNDS (default 2), LOGITS=0 skips the logits.
# Usage: limit.sh <model.gguf> <prompt file> [out dir]
set -u
M=$1; P="$(cat "$2")"; R=${3:-bench/results/s230/limit}; mkdir -p "$R"
THIS=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--provider cuda --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P")
summary() { echo "$(grep -E '^prompt:' "$1") | $(grep -E '^experts on disk' "$1" | grep -o 'read [0-9.]* GB\|waited [0-9.]* s' | tr '\n' ' ')"; }
run() { # name, cache, env...
  local name=$1 c=$2; shift 2
  env "$@" "$THIS" "$M" "${base[@]}" -n 1 --experts-on-disk --expert-cache "$c" > "$R/$name.log" 2>&1
  echo "$name $(summary "$R/$name.log")"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for c in ${CACHES:-0.6G 4G}; do
    run r${round}_nvme_${c}_ring "$c" SHARPLIGHT_EXPERT_READER=io_uring
    run r${round}_nvme_${c}_threads "$c" SHARPLIGHT_EXPERT_READER=threads
    for l in ${LIMITS:-6000 3000 1500}; do
      run r${round}_mbps${l}_${c}_ring "$c" SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=$l SHARPLIGHT_EXPERT_READER=io_uring
      run r${round}_mbps${l}_${c}_threads "$c" SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=$l SHARPLIGHT_EXPERT_READER=threads
    done
  done
done
[ "${LOGITS:-1}" = 0 ] && exit 0
"$THIS" "$M" "${base[@]}" --batch 2048 --logits "$R/logits_resident.bin" > "$R/logits_resident.log" 2>&1
for c in ${CACHES:-0.6G 4G}; do
  SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=6000 SHARPLIGHT_EXPERT_READER=io_uring "$THIS" "$M" "${base[@]}" --experts-on-disk --expert-cache "$c" --logits "$R/logits_$c.bin" > "$R/logits_$c.log" 2>&1
  cmp -s "$R/logits_$c.bin" "$R/logits_resident.bin" && echo "logits $c: identical to resident experts" || echo "logits $c: DIFFER"
done
(cd "$R" && sha256sum logits_*.bin > logits.sha256; rm -f logits_*.bin)
