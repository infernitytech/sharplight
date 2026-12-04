#!/bin/bash
# #1354: interleaved 2,048-row prompt steps of Qwen3-30B-A3B-NVFP4 (mix.sh) by setting, three rounds; prints the step line and the expert GEMMs.
# Taken during development (abab.log), before the down projection's 128-row tile took tensor copies by default: "bf16" was bf16 rows on the
# cp.async tile, "bf16_tmas" the default now; SHARPLIGHT_NATIVE_FP4_MOE_PERSIST (a persistent cp.async form of the grouped GEMM) was an
# experiment that is not in the branch (it gained nothing). Today "bf16" = "bf16_tmas" and "bf16_p1" = the default.
cd "$(dirname "$0")/../../.."
for i in 1 2 3; do
  bench/results/s1354/mix.sh f32_$i 0+256x8 SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=0 | head -6
  bench/results/s1354/mix.sh bf16_$i 0+256x8 | head -6
  bench/results/s1354/mix.sh bf16_tmas_$i 0+256x8 SHARPLIGHT_NATIVE_FP4_MOE_TMA_SINGLE=128 | head -6
  bench/results/s1354/mix.sh bf16_p1_$i 0+256x8 SHARPLIGHT_NATIVE_FP4_MOE_PERSIST=1 | head -6
done
