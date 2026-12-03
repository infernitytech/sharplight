# run from the repository root (#949); MM_Q4K / MM_DB / MM_HACK arms are experiment macros that were removed again
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s949; G=~/models/gguf/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf; L=~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
Q=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf
export QUIET_LOAD=${QUIET_LOAD:-12}
bench/results/s949/ab.sh $G 4 $S/one-gemma 3,4,8 def=- q40=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=1 q6k=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=8 \
  bucket0=SHARPLIGHT_METAL_MATVEC_ROWS=0 bucket0q40="SHARPLIGHT_METAL_MATVEC_ROWS=0 SHARPLIGHT_MV_MACROS=MM_BLK_ONE=1"
bench/results/s949/ab.sh $L 4 $S/one-llama 3,4,8 def=- q4k=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=4,MM_Q4K=2 q4k1=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=4,MM_Q4K=1 q6k=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=8
bench/results/s949/ab.sh $Q 4 $S/q8 4,8,12,16 def=- norep=SHARPLIGHT_NO_REPACK=1 norepblk="SHARPLIGHT_NO_REPACK=1 SHARPLIGHT_MV_MACROS=MM_BLK_ONE=2,MM_BLK_TWO=11"
for d in one-gemma one-llama q8; do python3 bench/results/s949/summary.py $S/$d def; done
