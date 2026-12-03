#!/bin/bash
# usage (repo root): cli.sh <rounds> <main-checkout> <providers...>: --bench 512 of TinyLlama AQLM, interleaved arms (benchmarks §382):
# main (the main checkout's CLI, decoded panels as in #519), panel (this branch), noslots (SHARPLIGHT_CODEBOOK_PANEL_SLOTS=0), dense (SHARPLIGHT_AQLM_DENSE=1)
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json}
S=samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
LOG=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s635.log
for r in $(seq 1 $1); do for p in ${@:3}; do for arm in main panel noslots dense; do
  unset SHARPLIGHT_CODEBOOK_PANEL_SLOTS SHARPLIGHT_AQLM_DENSE; bin=$S
  [ $arm = main ] && bin=$2/$S
  [ $arm = noslots ] && export SHARPLIGHT_CODEBOOK_PANEL_SLOTS=0
  [ $arm = dense ] && export SHARPLIGHT_AQLM_DENSE=1
  $bin $M --provider $p --bench ${B:-512} > $LOG 2>&1
  echo "$p $arm run=$r load=$(cut -d' ' -f1 /proc/loadavg) $(grep -ao 'prefill median of 5: [^|]*' $LOG) $(grep -ao 'per run: prefill [^,]*' $LOG) device=$(grep -ao 'slot 0 [^:]*' $LOG)"
done; done; done
