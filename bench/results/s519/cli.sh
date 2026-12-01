#!/bin/bash
# usage (repo root): cli.sh <rounds> <providers...>: --bench 512 of the codebook kernels only, the decoded panel and the dense fallback, interleaved (benchmarks §243.5)
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json}
S=samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
for r in $(seq 1 $1); do for p in ${@:2}; do for arm in codes panel dense; do
  unset SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS SHARPLIGHT_AQLM_DENSE
  [ $arm = codes ] && export SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS=0 SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS=0
  [ $arm = dense ] && export SHARPLIGHT_AQLM_DENSE=1
  $S $M --provider $p --bench ${B:-512} > /tmp/s519.log 2>&1 & pid=$!; mem=0
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F, -v p=$pid '$1==p{print $2+0}'); [ "${m:-0}" -gt $mem ] && mem=$m; sleep 0.1; done
  echo "$p $arm run=$r load=$(cut -d' ' -f1 /proc/loadavg) peakMiB=$mem $(grep -aoE "Compiled 'decode' in [0-9]+ ms" /tmp/s519.log) $(grep -ao 'prefill.*per run' /tmp/s519.log | tr -s ' ') device=$(grep -ao 'slot 0 [^:]*' /tmp/s519.log)"
done; done; done
