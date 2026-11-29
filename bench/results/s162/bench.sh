#!/bin/bash
# MatMulId integer GEMM (#224): prefill 512 / decode on --cpu, per tier, expert GEMM on (16 items) / off (MOE_MIN_ITEMS huge) / all int GEMM off.
CLI=${CLI:-samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
P=${1:-512}
MODELS=${MODELS:-"$HOME/models/gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf $HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf"}
for round in ${ROUNDS:-1 2}; do
for m in $MODELS; do
for isa in avx512vnni avx2 v128; do
for mode in moe16 moeoff gemm0; do
  case $mode in
    moe16) env="SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=16";;
    moeoff) env="SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=1000000";;
    gemm0) env="SHARPLIGHT_CPU_INT_GEMM=0";;
  esac
  r=$(env $env SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_THREADS=16 taskset -c 0-15 dotnet $CLI $m --cpu --batch 512 --bench $P 2>&1 | tail -1)
  pf=$(echo "$r" | grep -o "best [0-9]* ms = [0-9.]* tok/s" | head -1 | awk '{print $5}')
  pm=$(echo "$r" | grep -o "prefill median of 5: [0-9.]* ms = [0-9.]* tok/s" | awk '{print $8}')
  dc=$(echo "$r" | grep -o "decode: best [0-9.]*" | awk '{print $3}')
  echo "$round $(basename $m .gguf) $isa $mode prefill_best=$pf prefill_median=$pm decode_best=$dc load=$(cut -d' ' -f1 /proc/loadavg)"
done; done; done; done
