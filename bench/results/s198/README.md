# §198 raw data (#388): int8 MMA GEMM thresholds on Blackwell sm_120 with the raw ring (RTX PRO 4500 Blackwell)

- `mb_{def,nat}{1,2}_rows<R>.txt` (`logs/` the full output with the profile reports): `run_mb.sh` (Q4_K / Q5_K / Q6_K at 80 / 96 / 128 /
  192 / 256 / 512 rows) and `run_mb_q6.sh` (Q6_K at 1024 / 2048), both through `mb.sh <tag> [env...]` (BenchTests.MatMulPrefill on CUDA,
  default shapes, 4 weight copies), order def1 / nat1 per row count, then round 2. `def` = lowering defaults of the time (Q4_K / Q5_K
  from 256 rows, Q6_K on the f16 GEMMs), `nat` = `SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q6_k,q8_0`.
- `e2e_{def,mr65,q6,all}_r{1,2,3}.txt`: `ROUNDS=3 LENS="96 128 192 256 512 2048" run_e2e.sh`; `e2e_long/`: `OUT=e2e_long ROUNDS=2
  LENS="1024 4096 8192" run_e2e.sh` (Qwen3-8B Q4_K_M, `sharplight --bench N`, the prefill line of `bench/s74_feed.sh`; variants in the
  script header, interleaved per length).
- `new_q6k1024/`: `run_new.sh` with a build that also served Q6_K from 1024 rows (rejected); `new/`: `LENS="96 128 192 256 512 2048"
  run_new.sh` with the final build (`new` = defaults of this branch, `old` = the previous rules by env).
- `summary.txt`: `python3 summarize.py` (best-of-2 MatMulPrefill tables, all prefill tables).
