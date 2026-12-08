#!/bin/bash
# #1899: the Qwen3.8-27B-NVFP4 FP8 prompt GEMMs as the engine compiles them above 256 rows (SHARPLIGHT_CUDA_DUMP_SOURCE of a 2,048-row
# step): ./<prefix>_<shape> with extra flags $@. in: MULTI 2 (GDN q/k/v f32 + z bf16: Y16_MIN=0 Y16_MIN_1=1), F8N_WIDE; qkv: MULTI 3 (f32),
# F8N_WIDE; o [6144 -> 5120] and dn [17408 -> 5120]: F8N_WIDE with the in-place residual add (F8N_RES); gu: the dual gate / up with E4M3
# rows (QOUT, QCAP = XCAP; 128-row tile). XCAP = $XCAP (the engine: the step's row capacity; default 8192 here).
p=$1; shift; X=${XCAP:-8192}
bash build.sh ${p}_in 5120 16384 -DMULTI=2 -DMULTI_O1=10240 -DY16_MIN=0 -DY16_MIN_1=1 -DF8N_WIDE=1 "$@" &
bash build.sh ${p}_qkv 5120 14336 -DMULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 -DF8N_WIDE=1 "$@" &
bash build.sh ${p}_o 6144 5120 -DF8N_RES=1 -DF8N_WIDE=1 "$@" &
bash build.sh ${p}_dn 17408 5120 -DF8N_RES=1 -DF8N_WIDE=1 "$@" &
bash build.sh ${p}_gu 5120 17408 -DDUAL=1 -DQOUT=1 -DQCAP=$X -include epi.h "$@" &
wait
