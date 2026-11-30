# §189 raw data (#352)

- `harness.txt`, `harness_ablation.txt`: `harness.sh` (bench/s216_mmq/bench_mmq.cu, staged form `MQN_RAW=0` vs the raw ring; minimum
  of 3 interleaved runs, each the minimum of 20 launches after 200 warm-up launches, L2 flushed; SM cycles per block from clock64).
  The ablation run: `SHAPES="-DK=12288 -DN=4096 -DTT=2048" VARIANTS="staged:-DMQN_RAW=0;raw:;noepi:-DMQN_DEBUG_NOEPI=1;..." harness.sh`.
- `mb_{old,raw}{1,2}_rows{512,2048}.txt`: `ROWS=<rows> mb.sh <tag> [SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0]` (BenchTests.MatMulPrefill,
  CUDA, Q4_K, 4 weight copies), order old1 / raw1 / old2 / raw2 per row count.
- `{old,raw}-r{1,2}/`: `[SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0] LENS="512 2048 8192" DEPTHS="" SEQS="" bench/s74_feed.sh <dir> qwen3-8b
  ~/models/gguf/feed/Qwen3-8B-Q4_K_M.gguf cuda sharplight`, order old-r1, raw-r1, old-r2, raw-r2.
