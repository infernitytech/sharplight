#!/bin/bash
# REPO = the sharplight checkout, WORK = a scratch folder holding docs.txt (cat docs/*.md at 14e4cd2d) and the packages
P=$REPO/bench/PplBench/bin/Release/net11.0/PplBench
cd $WORK; mkdir -p out
types="q8_0 q6_k q5_k q5_1 q5_0 q4_k q4_1 q4_0 f16 bf16"
export P
# GPU serially
for m in qwen smol; do for t in $types; do
  for v in vulkan:1024 vulkan:1 vulkan:6 vulkan:8 vulkan:32 cuda:1024 cuda:1 cuda:6; do
    f=out/$m-$t-${v%:*}-c${v#*:}.log; grep -q "predictions, mean" $f 2>/dev/null && continue
    $P $m-$t.slm --text docs.txt --provider ${v%:*} --seq 1024 --tokens 4096 --chunk ${v#*:} > $f 2>&1 || echo "FAIL $v $m $t"
  done; done; done
# Q8_0 single rows on the f32 matvec on Vulkan
for m in qwen smol; do
  $P $m-q8_0.slm --text docs.txt --provider vulkan --seq 1024 --tokens 4096 --chunk 1 --exact-q8 1 > out/$m-q8_0-vulkanexact-c1.log 2>&1 || echo "FAIL exact $m"
done
# Vulkan decode steps without the int-dot matvec
for x in smol-q8_0 smol-q6_k smol-q5_k smol-q5_0 smol-q4_k smol-q4_0 qwen-q6_k qwen-q4_k qwen-q4_0; do for c in 1 6; do
  SHARPLIGHT_MMVQ_MAX_ROWS=0 $P $x.slm --text docs.txt --provider vulkan --seq 1024 --tokens 4096 --chunk $c > out/$x-vulkan-nommvq-c$c.log 2>&1 || echo "FAIL nommvq $x"
done; done
# CPU f32 activations and default
for m in qwen smol; do for t in $types; do
  grep -q "predictions, mean" out/$m-$t-cpu-c1024.log 2>/dev/null && continue
  SHARPLIGHT_CPU_INT_DOT_EXCLUDE=. SHARPLIGHT_CPU_INT_GEMM=0 SHARPLIGHT_CPU_THREADS=16 nice $P $m-$t.slm --text docs.txt --provider cpu --seq 1024 --tokens 4096 --chunk 1024 > out/$m-$t-cpuf32-c1024.log 2>&1 || echo "FAIL cpuf32 $m $t"
  SHARPLIGHT_CPU_THREADS=16 nice $P $m-$t.slm --text docs.txt --provider cpu --seq 1024 --tokens 4096 --chunk 1024 > out/$m-$t-cpu-c1024.log 2>&1 || echo "FAIL cpu $m $t"
done; done
echo ALLDONE
