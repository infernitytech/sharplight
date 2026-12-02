#!/bin/zsh
# #854 (benchmarks §315): unprofiled prefill, fm's tensor form against the simdgroup form, interleaved twice.
# usage: SHARPLIGHT_CLI=<path to Sharplight.Cli.dll> ab.sh <gguf> <prompt rows>
for r in 1 2; do for tm in 1 0; do
  v=$(SHARPLIGHT_ATTN_FM_TM=$tm dotnet $SHARPLIGHT_CLI $1 --provider metal --ctx 8192 --kv-type q8_0 --batch 512 --bench $2 2>&1 | grep -o "prefill median of 5: [0-9.]* ms = [0-9.]* tok/s")
  echo "SHARPLIGHT_ATTN_FM_TM=$tm $v"
done; done
