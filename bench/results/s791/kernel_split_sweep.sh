#!/bin/bash
cd /home/bglueck/.mgent/workspaces/sharplight~multi/slot-1/sharplight
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf
for N in 144 192 160 224 208; do for v in "SHARPLIGHT_GEMM_SKIP=0" "X=1" "EXP791_SPLIT=8" "EXP791_SPLIT=16" "EXP791_SPLIT=32"; do
 out=$(env $v SHARPLIGHT_CUDA_PROFILE=1 timeout 900 $CLI $M --provider cuda --bench $N --ctx 600 2>&1)
 g=$(echo "$out" | grep -E "12288→4096\] q6_k split-k gemm_cm2" | head -1 | awk '{print $6}')
 r=$(echo "$out" | grep -E "split-k reduce" | head -1 | awk '{print $1}')
 t=$(echo "$out" | grep -E "^GPU time" | head -1)
 e=$(echo "$out" | grep -E "rror|xception" | head -1)
 echo "N=$N [$v] gemm_min_us=$g reduce_total_ms=$r $t $e"
done; done
