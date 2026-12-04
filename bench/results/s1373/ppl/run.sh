#!/bin/bash
# #1373 PPL check (docs/benchmarks/1373.md): all 145 wikitext-2 windows of Qwen/Qwen3.8-27B-FP8 (bench/s1329/ppl.sh), f32 against bf16 q / k / v
# under Reduced and Strict; compare with bench/s1329/paired.py red_off.log red_on.log ... Run after `dotnet build bench/PplBench -c Release`.
O=${OUT:-$(cd "$(dirname "$0")" && pwd)}
cd "$(dirname "$0")/../../../.." || exit 1
export MODEL=${MODEL:-$HOME/models/s1292/Qwen3.8-27B-FP8} PPL_ARGS="--tokens 1000000"
LOG=$O/red_off.log bash bench/s1329/ppl.sh red_off SHARPLIGHT_MATRIX_PRECISION=reduced SHARPLIGHT_QKV_OUT_BF16=0
LOG=$O/red_on.log bash bench/s1329/ppl.sh red_on SHARPLIGHT_MATRIX_PRECISION=reduced
LOG=$O/strict_off.log bash bench/s1329/ppl.sh strict_off SHARPLIGHT_QKV_OUT_BF16=0
LOG=$O/strict_on.log bash bench/s1329/ppl.sh strict_on SHARPLIGHT_QKV_OUT_BF16=1
