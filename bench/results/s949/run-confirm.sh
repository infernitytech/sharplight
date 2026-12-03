# run from the repository root (#949); MM_Q4K / MM_DB / MM_HACK arms are experiment macros that were removed again
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s949; G=~/models/gguf/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf; L=~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
Q=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf
export QUIET_LOAD=12
bench/results/s949/ab.sh $G 5 $S/c-gemma 3,4,8 def=- c3="SHARPLIGHT_METAL_MATVEC_ROWS=0 SHARPLIGHT_MV_MMA_MIN_ROWS=3 SHARPLIGHT_MV_MACROS=MM_BLK_ONE=1" c4="SHARPLIGHT_METAL_MATVEC_ROWS=0 SHARPLIGHT_MV_MACROS=MM_BLK_ONE=1" one="SHARPLIGHT_MV_MACROS=MM_BLK_ONE=1"
bench/results/s949/ab.sh $L 5 $S/c-llama 3,4,8 def=- v1=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=4,MM_Q4K=1
bench/results/s949/ab.sh $Q 5 $S/c-qwen 3,4,8 def=- v1=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=4,MM_Q4K=1
for d in c-gemma c-llama c-qwen; do python3 bench/results/s949/summary.py $S/$d def; done
