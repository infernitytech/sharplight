# run from the repository root (#949); MM_Q4K / MM_DB / MM_HACK arms are experiment macros that were removed again
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s949; L=~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
QUIET_LOAD=12 bench/results/s949/ab.sh $L 5 $S/q4k 4,8,12,16 def=- blk=SHARPLIGHT_MV_MACROS=MM_BLK=1 v1=SHARPLIGHT_MV_MACROS=MM_BLK=1,MM_Q4K=1 v2=SHARPLIGHT_MV_MACROS=MM_BLK=1,MM_Q4K=2
python3 bench/results/s949/summary.py $S/q4k def
