#!/usr/bin/env bash
# Section 206 (section 203's script with a provider choice): prefill of the disk layers on Vulkan (this build, streamed from the expert cache's
# imported slots) against a baseline build (main before #405: the disk layers' prompt passes on the CPU) and against this build on CUDA, at caches
# below and above one layer's experts. The last-token logits are compared with resident experts on the same placement, per provider.
# CACHES (default "0.6G 4G"), ROUNDS (default 2), DECODE=0 skips the 64-token runs, LOGITS=0 the logits, DEVICE (Vulkan index, default 0).
# Usage: prefill.sh <baseline cli> <model.gguf> <prompt file> [out dir]
set -u
BASE=$1; M=$2; P="$(cat "$3")"; R=${4:-bench/results/s206/run1}; mkdir -p "$R"
THIS=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
args() { # provider
  # CUDA_VISIBLE_DEVICES picks the CUDA device, SHARPLIGHT_VK_DEVICES the Vulkan one.
  echo "--provider $1 --cpu-offload --gpu-mem 6 --ctx 4096 --chat"
}
export SHARPLIGHT_VK_DEVICES=${DEVICE:-0}
summary() { # log
  echo "$(grep -E '^prompt:' "$1") | $(grep -E '^experts on disk' "$1" | grep -o 'read [0-9.]* GB\|waited [0-9.]* s\|predicted [0-9]* reads, [0-9]* used' | tr '\n' ' ')"
}
run() { # name, cli, provider, cache, tokens
  local name=$1 cli=$2 provider=$3 c=$4 n=$5
  nice -n 5 "$cli" "$M" $(args "$provider") -p "$P" -n "$n" --experts-on-disk --expert-cache "$c" > "$R/$name.log" 2>&1
  echo "$name $(summary "$R/$name.log")"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for c in ${CACHES:-0.6G 4G}; do
    run r${round}_${c}_vulkan_base "$BASE" vulkan "$c" 1
    run r${round}_${c}_vulkan_this "$THIS" vulkan "$c" 1
    run r${round}_${c}_cuda_this "$THIS" cuda "$c" 1
  done
  for p in vulkan cuda; do
    nice -n 5 "$THIS" "$M" $(args "$p") -p "$P" -n 1 --batch 2048 > "$R/r${round}_resident_$p.log" 2>&1
    echo "r${round}_resident_$p $(summary "$R/r${round}_resident_$p.log")"
  done
done
if [ "${DECODE:-1}" != 0 ]; then
  for c in ${CACHES:-0.6G 4G}; do
    run decode_${c}_vulkan_base "$BASE" vulkan "$c" 64
    run decode_${c}_vulkan_this "$THIS" vulkan "$c" 64
    run decode_${c}_cuda_this "$THIS" cuda "$c" 64
  done
fi
[ "${LOGITS:-1}" = 0 ] && exit 0
for p in vulkan cuda; do
  nice -n 5 "$THIS" "$M" $(args "$p") -p "$P" --batch 2048 --logits "$R/logits_${p}_resident.bin" > "$R/logits_${p}_resident.log" 2>&1
  for c in ${CACHES:-0.6G 4G}; do
    nice -n 5 "$THIS" "$M" $(args "$p") -p "$P" --experts-on-disk --expert-cache "$c" --logits "$R/logits_${p}_$c.bin" > "$R/logits_${p}_$c.log" 2>&1
    cmp -s "$R/logits_${p}_$c.bin" "$R/logits_${p}_resident.bin" && echo "$p $c: identical to resident experts" || echo "$p $c: DIFFER from resident experts"
  done
done
(cd "$R" && sha256sum logits_*.bin > logits.sha256)
