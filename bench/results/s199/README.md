# §199 raw data (#391): Q6_K on the int8 MMA GEMM from 1024 rows on Blackwell, smaller batches lowered as with Q6_K off (RTX PRO 4500 Blackwell)

- `ab/e2e_{new,off}_r{1,2,3}.txt`: `run_ab.sh` (Qwen3-8B Q4_K_M, `sharplight --bench N`, the prefill line; `new` = this branch's defaults,
  `off` = `SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0`, i.e. main's Blackwell rules; interleaved per length, 3 rounds). `ab/e2e_gpu.txt`:
  `bench/gpu_check.sh` before the runs (the first line is the other GPU, busy with someone else's job).
- `profiles/`: `SHARPLIGHT_CUDA_PROFILE=1 sharplight ... --bench N` prefill tables at 512 / 2048 tokens: `new`, `off`, and `prefix` = this
  branch with the dual gate / up writing the down projection's q8_1 rows from its own 65 rows (the behaviour of the rejected §198 build).
- `summary.txt`: `python3 summarize.py`.
