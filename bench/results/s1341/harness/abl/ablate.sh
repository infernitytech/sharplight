#!/bin/bash
# Energy split by ablation of gemm_fp8_tma.cu (abl/mkabl.py) at 2,048 rows: o [6144 -> 5120] and down [17408 -> 5120].
# usage (from harness/): bash abl/ablate.sh > abl/ablate.txt
python3 abl/mkabl.py ../../../../src/Sharplight.Shaders/Kernels/gemm_fp8_tma.cu abl/gemm_fp8_abl.cu
V=("full" "plain -DABL_PLAIN=1" "nomma -DABL_NOMMA=1" "nocopy -DABL_NOCOPY=1" "nostore -DABL_NOSTORE=1" "loads -DABL_NOMMA=1 -DABL_NOCOPY=1")
for v in "${V[@]}"; do set -- $v; for sh in "o 6144" "dn 17408"; do set -- $v; n=$1; shift; f="$*"; set -- $sh
  bash build.sh abl/ab_${n}_$1 $2 5120 "-DKERNEL_SRC=\"abl/gemm_fp8_abl.cu\"" $f | grep -i error; done; done
for r in ${ROUNDS:-1 2}; do for v in "${V[@]}"; do set -- $v; for sh in o dn; do echo "$sh $1: $(SUSN=3000 NOCHECK=1 ./abl/ab_$1_$sh 2048 5 | tail -1)"; done; done; done
