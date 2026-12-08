#!/bin/bash
# #1899: energy split of the engine's FP4 prompt GEMMs by ablation (kern.cu = gemm_fp4_native.cu + #1564's experiments.patch + EXP_NOMMA,
# abl.patch), each held ~SEC s at the cap: k = full kernel, ns = no store (EXP_NOSTORE), nc = no tensor copies (EXP_NOCOPY), nm = no MMAs
# (EXP_NOMMA), ncs = no copies and no store (compute only), ld = no copies and no MMAs (fragment / scale loads only); dn also res = with the
# engine's in-place residual add (F4_RES) and nsres. usage: ./ablate.sh > ablate.txt
for T in ${ROWS:-2048 8192}; do
  echo "# T=$T $(date +%H:%M) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
  for b in gu_k gu_ns gu_nc gu_nm gu_ncs gu_ld dn_k dn_kres dn_nsres dn_ns dn_nc dn_nm dn_ncs dn_ld; do ./cap.sh ./$b $T $b; done
done
