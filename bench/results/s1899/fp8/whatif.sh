#!/bin/bash
# #1899: output formats of the engine's FP8 prompt GEMMs, held ~SEC s at the cap (cap.sh), alternating with the engine form e_*:
#  y_in / y_qkv  every member stores bf16 (Y16_MIN=1 per member; the engine: in-projection member 0 and q / k / v store f32)
#  y_o / y_dn    no residual add (f32 product only)
#  r16_o / r16_dn the residual add on a bf16 stream (#1483's opt-in RES16_IN / RES16_OUT)
# usage: ./whatif.sh > whatif.txt
for r in ${ROUNDS:-1 2}; do for T in ${ROWS:-2048 8192}; do
  echo "# round $r T=$T $(date +%H:%M) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
  for b in e_in y_in e_qkv y_qkv e_o y_o r16_o e_dn y_dn r16_dn; do ./cap.sh ./$b $T $b; done
done; done
