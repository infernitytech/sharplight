#!/bin/bash
# #1373 isolated q / k / v GEMM [5120 → 12288 + 1024 + 1024] at 2,048 rows with #1341's harness (bench/results/s1341/harness): the 256 x 128
# tile storing f32 (w_qkv, main) and bf16 for all three members (w16_qkv, Y16_MIN / _1 / _2 = 1), against vLLM 0.33.0's cutlass_scaled_mm,
# alternating, three rounds. usage: run from bench/results/s1341/harness: bash ../../s1373/qkv.sh > ../../s1373/qkv.txt
bash build.sh w_qkv 5120 14336 -DMULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 -DF8N_WIDE=1 > /dev/null
bash build.sh w16_qkv 5120 14336 -DMULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 -DF8N_WIDE=1 -DY16_MIN=1 -DY16_MIN_1=1 -DY16_MIN_2=1 > /dev/null
for r in 1 2 3; do
  for b in w_qkv w16_qkv; do echo "$b $(SUSN=1500 NOCHECK=1 ./$b 2048 5 | tr '\n' ' ')"; done
  echo "vllm $(SUSN=1500 SHAPES=qkv:5120:14336 ~/.venvs/vllm/bin/python vllm_scaled_mm.py 2048 2>/dev/null | grep cutlass_scaled_mm)"
done
