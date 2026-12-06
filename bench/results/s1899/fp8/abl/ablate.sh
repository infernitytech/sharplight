#!/bin/bash
# #1899: energy split by ablation of gemm_fp8_tma.cu (abl/mkabl.py) in the engine's forms (engine.sh): in-projection (MULTI 2, F8N_WIDE),
# o and down (F8N_WIDE + F8N_RES), each held ~SEC s at the cap (cap.sh). usage (from fp8/): bash abl/ablate.sh > abl/ablate.txt
python3 abl/mkabl.py ${KSRC:-../../../../src/Sharplight.Shaders/Kernels/gemm_fp8_tma.cu} abl/gemm_fp8_abl.cu
V=("full" "nomma -DABL_NOMMA=1" "nocopy -DABL_NOCOPY=1" "nostore -DABL_NOSTORE=1" "loads -DABL_NOMMA=1 -DABL_NOCOPY=1")
for v in "${V[@]}"; do set -- $v; n=$1; shift; f="$*"
  bash build.sh abl/ab_${n}_in 5120 16384 -DMULTI=2 -DMULTI_O1=10240 -DY16_MIN=0 -DY16_MIN_1=1 -DF8N_WIDE=1 "-DKERNEL_SRC=\"abl/gemm_fp8_abl.cu\"" $f | grep -i error &
  bash build.sh abl/ab_${n}_o 6144 5120 -DF8N_RES=1 -DF8N_WIDE=1 "-DKERNEL_SRC=\"abl/gemm_fp8_abl.cu\"" $f | grep -i error &
  bash build.sh abl/ab_${n}_dn 17408 5120 -DF8N_RES=1 -DF8N_WIDE=1 "-DKERNEL_SRC=\"abl/gemm_fp8_abl.cu\"" $f | grep -i error &
done; wait
for T in ${ROWS:-2048}; do for sh in in o dn; do for v in "${V[@]}"; do set -- $v; ./cap.sh ./abl/ab_$1_$sh $T "$sh $1"; done; done; done
