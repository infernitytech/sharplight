# run from the repository root (#949); MM_Q4K / MM_DB / MM_HACK arms are experiment macros that were removed again
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s949; G=~/models/gguf/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf; L=~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
Q=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf
export QUIET_LOAD=12
for m in G:gemma L:llama Q:qwen; do
  bench/results/s949/ab.sh ${(P)${m%%:*}} 4 $S/final-${m#*:} 3,4,8,9,16 new=- main=BB=$SHARPLIGHT_SCRATCH/s949/bb-main/BatchBench.dll
done
for m in gemma llama qwen; do python3 bench/results/s949/summary.py $S/final-$m main; done
