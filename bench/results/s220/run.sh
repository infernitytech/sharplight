#!/bin/bash
# REPO = the sharplight checkout, WORK = a scratch folder holding docs.txt (cat docs/*.md at 14e4cd2d) and the packages
export SHARPLIGHT_CPU_THREADS=24
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
P=$REPO/bench/PplBench/bin/Release/net11.0/PplBench
cd $WORK; mkdir -p out
types="q8_0 q6_k q5_k q5_1 q5_0 q4_k q4_1 q4_0 f16 bf16"
# GPU serially
( for m in qwen smol; do for t in $types; do for c in 1024 1 6; do
  $P $m-$t.slm --text docs.txt --provider cuda --seq 1024 --tokens 4096 --chunk $c > out/$m-$t-cuda-c$c.log 2>&1; echo "cuda $m $t c$c $?"; done; done; done ) &
# CPU, 4 at a time
( for m in qwen smol; do for t in $types; do for c in 1024 8; do echo "$m $t $c"; done; done; done | xargs -P 4 -L 1 bash -c 'nice '$P' $0-$1.slm --text docs.txt --provider cpu --seq 1024 --tokens 4096 --chunk $2 > out/$0-$1-cpu-c$2.log 2>&1; echo "cpu $0 $1 c$2 $?"' ) &
wait
echo ALLDONE
