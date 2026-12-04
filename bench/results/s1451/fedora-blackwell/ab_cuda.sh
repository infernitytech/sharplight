#!/bin/bash
cd <repo>
H=$(hostname -s); O=$HOME/scratch/s1451/ab-cuda; mkdir -p $O/prof
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=$HOME/models/s1292/Qwen3.8-27B-NVFP4
smi() { nvidia-smi --query-gpu=power.draw,pstate,temperature.gpu,clocks.sm --format=csv,noheader; }
echo "== vllm nvfp4 $(date) $(smi)"
OUT_DIR=$O/$H VLLM_VENV=$HOME/.venvs/vllm MODELS=qwen27b ROWS=nvfp4 ENGINES=vllm bench/s1292/run.sh cuda
echo "== sl nvfp4 $(date) $(smi)"
OUT_DIR=$O/$H MODELS=qwen27b ROWS="nvfp4 nvfp4-gguf" ENGINES=sharplight-cuda bench/s1292/run.sh cuda
echo "== qstore A/B $(date) $(smi)"
for N in 4096 32768; do for r in 1 2; do for q in 0 65; do
  echo "N=$N round=$r qstore=$q: $(SHARPLIGHT_FP4_QSTORE_MIN_ROWS=$q $CLI $M --provider cuda --bench $N --ctx $((N + 128)) --batch 2048 2>/dev/null | grep -E '^prefill|per run' | grep -oE 'per run: prefill [0-9.]+ ± [0-9.]+')"
done; done; done > $O/qstore_ab.txt
echo "== profiles $(date) $(smi)"
bench/BatchBench/bin/Release/net11.0/BatchBench $M --provider cuda --slots 2 --ctx 2304 --batch 2048 --modes greedy --reps 10 --text --mixed 0+2048x1 --profile 0 --profile-top 60 > $O/prof/sl_prompt2048.txt 2>&1
SHARPLIGHT_FP4_QSTORE_MIN_ROWS=65 bench/BatchBench/bin/Release/net11.0/BatchBench $M --provider cuda --slots 2 --ctx 2304 --batch 2048 --modes greedy --reps 10 --text --mixed 0+2048x1 --profile 0 --profile-top 60 > $O/prof/sl_prompt2048_qstore65.txt 2>&1
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 $HOME/.venvs/vllm/bin/python -I bench/s54_vllm_decode_profile.py $M --prefill 2048 --seqs 1 --batch 2048 --ctx 2304 --top 60 > $O/prof/vllm_prompt2048.txt 2>&1
echo "== cuda ab done $(date) $(smi)"
