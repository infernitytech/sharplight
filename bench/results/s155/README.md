# §155 raw data (issue #215): int8 MMA prompt GEMM on the RTX PRO 6000 Blackwell Max-Q (sm_120)

- `kernel_512_2048_copies1.txt`: BenchTests.MatMulPrefill, one weight copy (the quantize_q8_1 launch counted in full), rows 512 / 2048,
  default (f16 GEMMs) vs `SHARPLIGHT_NATIVE_MMQ=1` (every format on the int8 GEMM).
- `kernel_mid_rows_copies1.txt`, `kernel_copies4_old_vs_new.txt`: rows 112-2048, `SHARPLIGHT_NATIVE_MMQ=0` ("0") vs the first gating
  ("new": Q4_K / Q5_K / Q8_0 from 65 rows); the second with `SHARPLIGHT_BENCH_COPIES=4`.
- `feed/`: `bench/s74_feed.sh` (LENS="512 2048 8192 32768" DEPTHS="" SEQS=""), two interleaved rounds of old (`SHARPLIGHT_NATIVE_MMQ=0`),
  new (first gating, Q6_K excluded, from 65 rows) and all (`SHARPLIGHT_NATIVE_MMQ=1`); llama.cpp b11177 CUDA 12.8 build. The decode
  depth / batched lines failed because DEPTHS / SEQS were empty (not measured).
- `gemma_interleave.txt`, `short_prompts.txt`: `sharplight --bench N` interleaved, first gating.
- `prefill_old_vs_new_round1.txt`: 96-32768 tokens, second gating (Q8_0 from 128, K-quants from 256), before the norm-copy bound and the
  scratch-slot fix.
- `prefill_final.txt`: the shipped gating (with the norm-copy bound and the scratch-slot fix) vs `SHARPLIGHT_NATIVE_MMQ=0`, two
  interleaved rounds, 96-8192 tokens (`sharplight <gguf> --provider cuda --bench N --ctx N+256`).
- `logits/`: `run.sh`, the three prompts and the `--logits` logs (new = default, old = `SHARPLIGHT_NATIVE_MMQ=0`, cpu = CPU default);
  the f32 CPU reference ran with `SHARPLIGHT_CPU_INT_GEMM=0 SHARPLIGHT_DISABLE_FEATURES=int_dot`. The .bin files are not kept.
