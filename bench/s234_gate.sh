#!/bin/bash
# Queue of docs/benchmarks.md section 234: bench/s42_gap.sh or bench/s16_serve.sh for three models and both engines, gated on the SM
# use of other processes (nvidia-smi pmon): a run starts when it is <= LIMIT % over 10 s and the host's 1 min load average is <= MAX_LOAD,
# and counts only when the SM mean over the seconds in which the engine works (bench/s234_foreign.py) is <= LIMIT; otherwise it goes to
# disturbed/ and is repeated (4 tries). Only the Qwen3-8B-FP8 serving passes (serve_qwen_*) were taken with the load wait.
# usage: s234_gate.sh <gap|serve> <outname>   env: MODELS (names of the table below, or name=checkpoint-dir pairs for other
#        models, #1020), ENGINES, ROUNDS (3), CONCS ("16 64"), OUT_ROOT, MODEL_DIR, VLLM_VENV, LIMIT (6),
#        MAX_LOAD (4), PMON_GPU (nvidia-smi index / UUID of the measured GPU; default the first of CUDA_VISIBLE_DEVICES),
#        VLLM_ARGS (gap: vllm_single.py arguments), VLLM_SERVE_ARGS / SL_SERVE_ARGS (serve: extra server arguments, e.g. "--kv-cache-dtype fp8"),
#        JIT_CUDA (toolkit with nvcc for FlashInfer, vLLM's attention for gpt-oss-20b), JIT_MODELS (more model names whose vLLM runs
#        get it, e.g. a ModelOpt checkpoint with an FP8 KV cache, whose FlashInfer attention is JIT-compiled too; #1021)
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0} VLLM_VENV=${VLLM_VENV:-$HOME/.venvs/vllm} VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0 QUIET_GPU=0
# The gate and the monitors watch only the measured GPU (multi-GPU hosts: other agents' jobs on the other card are not foreign load).
G=${PMON_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
R=${OUT_ROOT:-$PWD/bench/results/s234}; LIMIT=${LIMIT:-6}; MAX_LOAD=${MAX_LOAD:-4}
M=${MODEL_DIR:-$HOME/models/hfsnap}
declare -A P=([qwen3-8b-fp8]=$M/Qwen3-8B-FP8 [llama-3.1-8b-bf16]=$M/Llama-3.1-8B-Instruct [gpt-oss-20b]=$M/gpt-oss-20b)
MODELS=${MODELS:-"qwen3-8b-fp8 llama-3.1-8b-bf16 gpt-oss-20b"}
NAMES=""; for X in $MODELS; do if [[ $X == *=* ]]; then P[${X%%=*}]=${X#*=}; X=${X%%=*}; fi; NAMES="$NAMES $X"; done; MODELS=$NAMES
KIND=$1; O=$R/$2; mkdir -p $O
mon() { nvidia-smi pmon -i $G -s u -d 1 > $1.pmon.txt 2>&1 & MONP=$!; nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_event_reasons.active --format=csv -l 2 > $1.smi.txt 2>&1 & SMIP=$!; uptime > $1.load; }
unmon() { kill $MONP $SMIP; wait $MONP $SMIP 2>/dev/null; uptime >> $1.load; }
quiet() { # wait up to 20 min for foreign SM use <= LIMIT over 10 s and a 1 min load average of the host <= MAX_LOAD
  for i in $(seq 60); do nvidia-smi pmon -i $G -s u -d 1 -c 10 > $1; f=$(python3 bench/s234_foreign.py $1 | cut -d' ' -f1); l=$(cut -d' ' -f1 /proc/loadavg)
    awk "BEGIN{exit !($f<=$LIMIT && $l<=$MAX_LOAD)}" && return; sleep 10; done; echo "never quiet (foreign SM $f %, load $l)"; }
run1() { # dir
  if [ $KIND = gap ]; then SL_ARGS="--provider cuda" bench/s42_gap.sh $1 $N $E ${P[$N]}; echo rc=$?
  else
    if [ $E = sharplight ]; then A=(--provider cuda $SL_SERVE_ARGS); else A=($VLLM_SERVE_ARGS); fi
    OUT_DIR=$1 ROUNDS=${ROUNDS:-3} timeout 2400 bench/s16_serve.sh $E $N ${P[$N]} "${CONCS:-16 64}" "${A[@]}" > $1/run_${E}_$N.log 2>&1; echo rc=$?
  fi; }
for N in $MODELS; do for E in ${ENGINES:-sharplight vllm}; do
  # FlashInfer's attention (gpt-oss, sliding windows) is JIT-compiled and needs nvcc.
  if [ $E = vllm ] && [[ " gpt-oss-20b $JIT_MODELS " == *" $N "* ]]; then export CUDA_HOME=${JIT_CUDA:-$HOME/.local/cuda-13.2} NVCC_CCBIN=/usr/bin/g++-15 CXX=/usr/bin/g++-15 CC=/usr/bin/gcc-15; else unset CUDA_HOME NVCC_CCBIN CXX CC; fi
  for TRY in 1 2 3 4; do
    D=$O/.try/${KIND}_${E}_$N; rm -rf $D; mkdir -p $D; T=$D/mon_${KIND}_${E}_$N
    quiet $T.before.txt; echo "$(date +%T) $KIND $2 $E $N try $TRY"
    mon $T; run1 $D; unmon $T
    f=$(python3 bench/s234_foreign.py $T.pmon.txt); echo "foreign mean max secs: $f" | tee $T.foreign.txt
    if awk "BEGIN{exit !(${f%% *}<=$LIMIT)}"; then cp -r $D/. $O/; break
    else mkdir -p $O/disturbed/try$TRY; cp -r $D/. $O/disturbed/try$TRY/; fi
  done; rm -rf $D; sleep 10
done; done; rmdir $O/.try; echo ALLDONE
