# #610 raw data: Blackwell Q4_K / Q5_K int8 MMA GEMM threshold and 64-row tiles on the 188-SM RTX PRO 6000 (docs/benchmarks/610.md)

`run_tile.sh <name> <gguf>`: `def` (defaults before #610: from 96 rows above 128 SMs), `m65` (`SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65
SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0`, the #610 default) and `m65bm64` (plus `SHARPLIGHT_NATIVE_MMQ_BM=64`) at
LENS="66 72 80 88 96 112 128 144 160 176 192 208 224", 3 rounds, order rotated. Qwen3-8B and Mistral-7B-Instruct-v0.3 Q4_K_M
(bartowski). `summary.txt` = `python3 summarize.py`. `tile_*_gpu.txt`: GPU state before and after each model's runs. Other processes
shared the GPU during part of the runs, so the medians are noisy.
