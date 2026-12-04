#!/bin/zsh
# #1218: serving bench of several concurrent prompts on Metal (paged cache, 16-row blocks: the serving default), BatchBench's engine mode:
# CHATS chats x (DEPTH prompt + GEN generated) at once, so the engine's 512-row steps batch several prompt chunks (prefill of several runs)
# and decode rows next to prompt chunks (the mixed form). Per configuration: the profiled attention of all steps (fm_kv16 included,
# --engine-profile) and the wall time of an unprofiled run, for main's behaviour (KVCONV_RUNS=1: only single-run steps convert, f16 caches in
# 16-row blocks read 16-key tiles in place) and #1218's (every run converts).
# usage: [KVT=q8_0|f16] [CHATS=4] [DEPTH=4096] [GEN=16] serve.sh <gguf>     (bench/BatchBench built in Release)
M=$1; shift
BB=$(dirname $0)/../../BatchBench/bin/Release/net11.0/BatchBench.dll
CHATS=${CHATS:-4}; DEPTH=${DEPTH:-4096}; GEN=${GEN:-16}; CTX=$((DEPTH + GEN + 16))
run() {
  dotnet $BB $M --provider metal --slots $CHATS --ctx $CTX --kv-tokens $((CHATS * CTX)) --kv-type ${KVT:-q8_0} --batch 512 \
    --depth $DEPTH --engine $CHATS --gen $GEN "$@" 2>&1
}
cfg() {
  local a=$(run --engine-profile --profile-top 100000 "$@" | grep " attention " | awk '{s+=$1} END {printf "%.0f", s}')
  local w=$(run "$@" | grep "^engine:" | grep -o "concurrent: [0-9.]* s, [0-9.]* completion tok/s, [0-9]* tok/s with prompts")
  echo "attn $a ms | $w"
}
for rep in 1 2; do
  echo "main  : $(cfg --toggle SHARPLIGHT_ATTN_FM_TM_KVCONV_RUNS=1 --toggle SHARPLIGHT_ATTN_FM_TM_KVCONV_F16=0)"
  echo "#1218 : $(cfg)"
done
