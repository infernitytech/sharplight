#!/bin/bash
# Section 142 (#66): grouped MXFP4 gemm_cm2 on Vulkan for gpt-oss prefill — expert-sorted single-base activation addresses and the
# dual gate / up GEMM's sorted f16 store (the down projection's gather skipped), against the previous forms.
#   MODEL=<gpt-oss-20b HF dir> bench/s142_moe_gemm.sh [prefill|profile|kernel]
# prefill: `--bench N` (one N-row chunk), the three settings interleaved, REPS times each.
# profile: per-node GPU times of one 2048-row prefill (SHARPLIGHT_VK_PROFILE=2), summed by kernel class.
# kernel:  BenchTests.MoePrefill (mxfp4, 2048 rows) for the addressing forms.
SL=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
MODEL=${MODEL:?set MODEL}
REPS=${REPS:-3}
what=${1:-prefill}
declare -A CFG=(
  [old]="SHARPLIGHT_GEMM_MACROS=X_ITEM_ADDR=1 SHARPLIGHT_MOE_SORTED_STORE_CM2=0"
  [addr]="SHARPLIGHT_MOE_SORTED_STORE_CM2=0"
  [new]=""
)
case $what in
  prefill)
    for t in 512 2048 8192; do for r in $(seq "$REPS"); do for c in old addr new; do
      res=$(env ${CFG[$c]} $SL "$MODEL" --provider vulkan --bench $t --ctx $((t + 256)) --batch $t 2>&1 | grep '^prefill' | cut -d'|' -f1)
      echo "pp$t $c rep$r | $res"
    done; done; done ;;
  profile)
    for c in old addr new; do
      echo "== $c"
      env ${CFG[$c]} SHARPLIGHT_VK_PROFILE=2 SHARPLIGHT_PROFILE_TOP=2000 $SL "$MODEL" --provider vulkan --bench 2048 --ctx 2304 --batch 2048 2>&1 \
        | awk '/prefill T=/{p=1; next} /^--- /{if (p) exit} p' | awk '/GPU time/{print; next} {
            c = "other"; if ($0 ~ /experts_gate_up/) c = "expert gate/up"; else if ($0 ~ /experts_down/) c = "expert down";
            else if ($0 ~ /moe_gather_x16/) c = "moe gather"; else if ($0 ~ /moe_range_fixup/) c = "range fixup";
            else if ($0 ~ / matmul /) c = "dense matmul"; else if ($0 ~ /attention/) c = "attention";
            a[c] += $1 } END { for (k in a) printf "%s: %.2f ms\n", k, a[k] }' | sort
    done ;;
  kernel)
    for c in old new; do
      echo "== $c"
      env ${CFG[$c]} SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=mxfp4 SHARPLIGHT_BENCH_ROWS=2048 \
        dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.MoePrefill" -showLiveOutput 2>&1 | grep -E "BENCH|matmul-id"
    done ;;
esac
