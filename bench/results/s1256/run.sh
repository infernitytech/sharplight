# run from the repository root (#1256): Q8_0R (repacked Q8_0) in matvec_mma's per-block form, Qwen3-0.6B Q8_0 on the Apple M6
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1256; Q=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf
export QUIET_LOAD=12
# forms (on the build before the default change, MM_BLK_TWO=11): f32 form, two-tile per-block (9-16 rows), one-tile per-block (5-8 rows)
bench/results/s949/ab.sh $Q 4 $S/q8r 5,8,9,12,16 def=- two=SHARPLIGHT_MV_MACROS=MM_BLK_TWO=27 one=SHARPLIGHT_MV_MACROS=MM_BLK_ONE=21
python3 bench/results/s949/summary.py $S/q8r def
# confirmation: this build (MM_BLK_TWO=27) against a copy of the previous build's BatchBench output folder in $S/bb-old
bench/results/s949/ab.sh $Q 4 $S/confirm 8,9,12,16 new=- old=BB=$S/bb-old/BatchBench.dll
python3 bench/results/s949/summary.py $S/confirm old
