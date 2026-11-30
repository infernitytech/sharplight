# §223 raw data (#390): Q4_K / Q5_K int8 MMA GEMM row threshold on the RTX PRO 6000 (188 SMs)

- `mb_{old,new}{1,2}_rows<R>.txt` (full output in `logs/`): `run_mb.sh` through `mb.sh`; `old` = `SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=256`,
  `new` = the defaults of the time (65 rows).
- `e2e_{qwen3-8b,mistral-7b}_*`: `run_e2e.sh <name> <gguf>`, LENS 96-512; `*-low_*`: LENS="66 72 80 88 112", same build (65 rows).
- `*-gated_*`: LENS="66 80 88 96 112 128" with the final build (96 rows above 128 SMs).
- `summary.txt`: `python3 summarize.py`.
- `retrieval-*.txt` are not part of this: the retrieval runs of issues #223 (`cuda-rtxpro4500`) and #444 (`{vulkan,cuda}-rtxpro6000`),
  docs/model-support.md section 35.1. The rows named `vulkan` are the GPU under test, so in the `cuda` files they ran on CUDA.
