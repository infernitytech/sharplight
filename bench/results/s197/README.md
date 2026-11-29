# §197 raw data (#358): raw ring vs staged form on the RTX PRO 4500 Blackwell (sm_120)

- `harness_q4k.txt`, `harness_q5k.txt`: `NVCC=/usr/local/cuda/bin/nvcc SM=120 bench/results/s189/harness.sh` (Q5_K:
  `EXTRA=-DMQN_FMT=5 SHAPES="-DK=12288 -DN=4096 -DTT=2048|-DK=4096 -DN=12288 -DTT=2048|-DK=4096 -DN=4096 -DTT=512"`).
- `mb_{old,raw}{1,2}_rows{512,2048}.txt`: `ROWS=<rows> mb.sh <tag> [SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0]` (BenchTests.MatMulPrefill,
  CUDA, Q4_K, 4 weight copies), order old1 / raw1 / old2 / raw2 per row count; `summary.txt` the best-of-2 table.
- `{old,raw}-r{1,2}/`: `[SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0] LENS="512 2048 8192" DEPTHS="" SEQS="" LLAMA_ROOT=/nonexistent
  bench/s74_feed.sh <dir> qwen3-8b ~/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf cuda sharplight`, order old-r1, raw-r1, old-r2, raw-r2.
  Empty `DEPTHS` / `SEQS` fall back to the script's defaults (`${X:-...}`), so the files also hold a depth-32768 decode line (the stale
  BatchBench binary of this checkout threw there; not rebuilt, not part of the A/B) and batched decode at 1 / 16 / 64 sequences.
