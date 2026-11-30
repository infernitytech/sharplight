# §200 raw data (#394): Q6_K on the int8 MMA GEMM on Blackwell only for weights of at least 4096 rows (RTX PRO 4500 Blackwell)

- `ab/e2e_{new,old}_r{1,2,3}.txt`: `run_ab.sh` (Qwen3-8B Q4_K_M, `sharplight --bench N`, the prefill line; `new` = this branch's defaults,
  `old` = `SHARPLIGHT_NATIVE_MMQ_Q6K_MIN_N=0`, i.e. the §199 rule (Q6_K at every width from 1024 rows); interleaved per length, 3 rounds).
  `ab/e2e_gpu.txt`: `bench/gpu_check.sh` before the runs (the first line is the other GPU, busy with someone else's job).
- `profiles/`: `SHARPLIGHT_CUDA_PROFILE=1 sharplight ... --bench N` prefill / decode tables at 512 / 1024 / 2048 tokens, `new` and `old`.
- `summary.txt`: `python3 summarize.py`.
