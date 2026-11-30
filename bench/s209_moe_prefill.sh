#!/bin/bash
# Section 209 (#202): Vulkan gpt-oss prefill — unsplit multi-output gemm_cm2 of q / k / v (biases in its store) and the expert slot
# sum read by the residual Add + RmsNorm, against both off.
#   MODEL=<gpt-oss-20b HF dir> bench/s209_moe_prefill.sh [prefill|profile]
SL=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
MODEL=${MODEL:?set MODEL}
REPS=${REPS:-3}
declare -A CFG=(
  [old]="SHARPLIGHT_MULTI_GEMM_DENSE_MIN_ROWS=0 SHARPLIGHT_NO_SLOT_SUM_FOLD=1"
  [new]=""
)
case ${1:-prefill} in
  prefill)
    for t in ${ROWS:-512 1024 2048 8192}; do for r in $(seq "$REPS"); do for c in old new; do
      echo "pp$t $c rep$r | $(env ${CFG[$c]} $SL "$MODEL" --provider vulkan --bench $t --ctx $((t + 256)) --batch $t 2>&1 | grep '^prefill' | cut -d'|' -f1,5)"
    done; done; done ;;
  profile)
    for c in old new; do
      echo "== $c"
      env ${CFG[$c]} SHARPLIGHT_VK_PROFILE=2 SHARPLIGHT_PROFILE_TOP=2000 $SL "$MODEL" --provider vulkan --bench 2048 --ctx 2304 --batch 2048 2>&1 \
        | awk '/prefill T=/{p=1; next} /^--- /{if (p) exit} p' \
        | awk '/GPU time/{print; next} / us  /{ ms = $1; sub(/.* us  /, ""); gsub(/layers\.[0-9]+\./, ""); gsub(/_[0-9]+/, "_#"); gsub(/\.[0-9]+/, ""); a[$0] += ms }
               END { for (k in a) printf "%.3f ms  %s\n", a[k], k }' | sort -rn | head -25
    done ;;
esac
