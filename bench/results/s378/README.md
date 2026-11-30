# §196 raw data (#378)

- `harness_q6k.txt`: `CCBIN=g++-15 VARIANTS="staged:-DMQN_RAW=0;raw:;rawu2:-DMQN_R6KB_UNROLL=2;rawu1:-DMQN_R6KB_UNROLL=1" harness.sh`
  (Q6_K, `EXTRA` default `-DMQN_FMT=6`). `harness.sh` is §189's with `CCBIN` and `@<kernel file>` variants.
- `harness_q8r.txt`: `EXTRA=-DMQN_FMT=8 VARIANTS="main:@<main's gemm_mmq_native.cu>;ring:" harness.sh` (Q8_0R weights from
  `bench_mmq.cu`'s FMT 8 generator).
- `mb_{raw,staged}{1,2}_rows{512,2048}.txt`: `ROWS=<rows> mb.sh <tag> [SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0]` (Q6_K).
- `prefill.txt` / `prefill_q8.txt`: `sharplight <gguf> --provider cuda --bench N --ctx N+256`, a build of main (eed7c775) vs this
  branch, interleaved, two rounds (Qwen3-8B Q4_K_M from unsloth/Qwen3-8B-GGUF; Qwen3-14B Q8_0).
- Bit-identity: `bench_mmq.cu` without `NOREF` prints `hash`; compare main's kernel / `-DMQN_RAW=0` with the default build.
