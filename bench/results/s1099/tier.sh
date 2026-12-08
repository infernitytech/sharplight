#!/usr/bin/env bash
# docs/benchmarks.md section 376 (#1099): the decode tier of routed experts on disk (the streamed bank keeps the experts decode selects most; decode passes
# of the disk layers compute those on the GPU in place, the rest on the CPU). Qwen3.6-35B-A3B UD-Q4_K_M at --gpu-mem 6 on CUDA, as in
# sections 230 / 331: decode with the tier (default) and without it (SHARPLIGHT_SPARSE_EXPERT_ROWS=0 turns every decode split off), on
# the real drive and an emulated 1.5 GB/s one; and the bound of section 331.2 measured: the host cache grown by the bank (0.6G -> 1.06G,
# 0.8 -> 1.3 GiB actual) without the tier.
# Usage: tier.sh <model.gguf> <prompt file> [out dir]   (LIMITS, CACHES, ROUNDS, N, PROVIDER (cuda; vulkan: #1309, pin with SHARPLIGHT_VK_DEVICES) override the defaults)
set -u
M=$1; P="$(cat "$2")"; R=${3:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1099}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--provider "${PROVIDER:-cuda}" --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P" -n "${N:-128}" --experts-on-disk)
run() {  # run <log> <cache> <limit MB/s or 0> [env...]
  local f=$1 c=$2 lim=$3; shift 3
  env SHARPLIGHT_LOAD_TIMING=1 SHARPLIGHT_EXPERT_READER=io_uring $([ "$lim" != 0 ] && echo SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=$lim) "$@" \
    nice -n 5 "$CLI" "$M" "${base[@]}" --expert-cache "$c" > "$f" 2>&1
  echo "$(basename "$f" .log): $(grep -aoE 'generated: [0-9]+ tok, [0-9.]+ tok/s' "$f") | tier fills $(grep -ac 'experts copied in' "$f") | $(grep -aoE 'hit rate [0-9.]+%' "$f"), $(grep -aoE 'read [0-9.]+ GB, waited [0-9.]+ s' "$f")"
}
for lim in ${LIMITS:-0 1500}; do for r in $(seq 1 "${ROUNDS:-2}"); do
  for c in ${CACHES:-0.6G}; do
    run "$R/tier_${lim}_${c}_$r.log" "$c" "$lim"
    run "$R/off_${lim}_${c}_$r.log" "$c" "$lim" SHARPLIGHT_SPARSE_EXPERT_ROWS=0
  done
  run "$R/bound_${lim}_1.06G_$r.log" 1.06G "$lim" SHARPLIGHT_SPARSE_EXPERT_ROWS=0
done; done
# Greedy decode with and without the tier (ids and each step's top-2 logit gap), and the prompt's last-token logits against resident experts.
for t in tier off; do
  env $([ $t = off ] && echo SHARPLIGHT_SPARSE_EXPERT_ROWS=0) "$CLI" "$M" "${base[@]}" --expert-cache 0.6G --trace "$R/trace_$t.json" > "$R/trace_$t.log" 2>&1
done
python3 - "$R" <<'PY'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/trace_{t}.json")) for t in ("tier", "off"))
d = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), len(a["ids"]))
print(f"greedy: {d} of {len(a['ids'])} tokens identical" + (f"; step {d}: top-2 gap {a['gaps'][d][1]} (tier) / {b['gaps'][d][1]} (off)" if d < len(a["ids"]) else ""))
PY
"$CLI" "$M" --provider "${PROVIDER:-cuda}" --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P" --batch 2048 --logits "$R/logits_resident.bin" > "$R/logits_resident.log" 2>&1
SHARPLIGHT_EXPERT_READER=io_uring "$CLI" "$M" --provider "${PROVIDER:-cuda}" --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P" --experts-on-disk --expert-cache 0.6G --logits "$R/logits_disk.bin" > "$R/logits_disk.log" 2>&1
cmp -s "$R/logits_disk.bin" "$R/logits_resident.bin" && echo "prompt logits: identical to resident experts" || echo "prompt logits: DIFFER"
