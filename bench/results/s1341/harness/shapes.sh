#!/bin/bash
# Builds the Qwen3.8-27B FP8 prompt shapes as ./<prefix>_<shape> with extra flags $@ (WIDE=1: without gu, which has no wide form)
# in: merged linear-attention in-projection (MULTI 2, both members bf16 out); qkv: MULTI 3 (f32); o; dn; gu: dual gate / up storing E4M3 rows (QOUT)
p=$1; shift
bash build.sh ${p}_in 5120 16384 -DMULTI=2 -DMULTI_O1=10240 -DY16_MIN=1 -DY16_MIN_1=1 "$@"
bash build.sh ${p}_qkv 5120 14336 -DMULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 "$@"
bash build.sh ${p}_o 6144 5120 "$@"
bash build.sh ${p}_dn 17408 5120 "$@"
[ -z "$WIDE" ] && bash build.sh ${p}_gu 5120 17408 -DDUAL=1 -DQOUT=1 -DQCAP=4096 -include epi.h "$@"
true
