#!/usr/bin/env bash
# Section 203 (section 202's script, run on 68a2a82ba96a's overlay NVMe with the thread reader): CUDA prefill of the disk layers, this build
# against a baseline build (main before #298, or round 15 = main before #398), at caches below and above one layer's experts, on the plain
# drive (DRIVES=nvme) and optionally with an emulated bandwidth limit (mbps6000: SHARPLIGHT_EXPERT_READ_LIMIT_MBPS, thread reader). Prompt runs generate one token (their bytes read are the prompt's), decode runs 64.
# The last-token logits of this build are compared with resident experts on the same placement (--cpu-offload --gpu-mem 6, 2048 rows).
# CACHES (default "0.6G 4G"), DRIVES (default "nvme mbps6000"), ROUNDS (default 2), DECODE=0 skips the 64-token runs, LOGITS=0 the logits.
# Usage: prefill.sh <baseline cli> <model.gguf> <prompt file> [out dir]
set -u
BASE=$1; M=$2; P="$(cat "$3")"; R=${4:-bench/results/s203/run1}; mkdir -p "$R"
THIS=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--provider cuda --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P")
summary() { # log
  echo "$(grep -E '^prompt:' "$1") | $(grep -E '^experts on disk' "$1" | grep -o 'read [0-9.]* GB\|waited [0-9.]* s\|predicted [0-9]* reads, [0-9]* used' | tr '\n' ' ')"
}
run() { # name, cli, cache, tokens, env...
  local name=$1 cli=$2 c=$3 n=$4; shift 4
  env "$@" nice -n 5 "$cli" "$M" "${base[@]}" -n "$n" --experts-on-disk --expert-cache "$c" > "$R/$name.log" 2>&1
  echo "$name $(summary "$R/$name.log")"
}
drive_env() { case $1 in mbps*) echo SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=${1#mbps} ;; *) echo X=1 ;; esac; }
for round in $(seq 1 "${ROUNDS:-2}"); do
  for d in ${DRIVES:-nvme}; do
    for c in ${CACHES:-0.6G 4G}; do
      run r${round}_${d}_${c}_base "$BASE" "$c" 1 $(drive_env $d)
      run r${round}_${d}_${c}_this "$THIS" "$c" 1 $(drive_env $d)
    done
  done
done
if [ "${DECODE:-1}" != 0 ]; then
  for c in ${CACHES:-0.6G 4G}; do
    run decode_nvme_${c}_base "$BASE" "$c" 64 X=1
    run decode_nvme_${c}_this "$THIS" "$c" 64 X=1
  done
fi
[ "${LOGITS:-1}" = 0 ] && exit 0
for d in ${DRIVES:-nvme}; do
  for c in ${CACHES:-0.6G 4G}; do
    env $(drive_env $d) nice -n 5 "$THIS" "$M" "${base[@]}" --experts-on-disk --expert-cache "$c" --logits "$R/logits_${d}_${c}.bin" > "$R/logits_${d}_${c}.log" 2>&1
  done
done
[ -f "$R/logits_resident.bin" ] || nice -n 5 "$THIS" "$M" "${base[@]}" --batch 2048 --logits "$R/logits_resident.bin" > "$R/logits_resident.log" 2>&1
for f in "$R"/logits_*_*.bin; do
  cmp -s "$f" "$R/logits_resident.bin" && echo "$(basename "$f"): identical to resident experts" || echo "$(basename "$f"): DIFFER from resident experts"
done
(cd "$R" && sha256sum logits_*.bin > logits.sha256)
