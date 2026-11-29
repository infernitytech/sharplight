# §191 raw data (#357)

- `harness_q5k.txt`: `EXTRA=-DMQN_FMT=5 harness.sh` (staged `MQN_RAW=0` vs the raw ring); `harness_q4k_rxn.txt`:
  `EXTRA=-DMQN_FMT=4 VARIANTS="rxn3:;rxn2:-DMQN_RXN=2" harness.sh` (run while the default was still 3); `harness_q5k_unroll.txt`:
  `MQN_RKB_UNROLL` 1 / 2 / 4. `harness.sh` is §189's (`bench/results/s189/harness.sh`), copied.
- `mb_{raw,staged}{1,2}_rows{512,2048}.txt`: `ROWS=<rows> mb.sh <tag> [SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0]` (Q5_K);
  `mb_q4rxn{2,3}_{1,2}_rows{512,2048}.txt`: `TYPES=q4_k ROWS=<rows> mb.sh <tag> [SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RXN=3]`.
- `prefill.txt`: `sharplight <Qwen3-8B-Q5_K_M / Q4_K_M gguf> --provider cuda --bench N --ctx N+256` with
  `SHARPLIGHT_NATIVE_MMQ_MACROS=` empty / `MQN_RAW=0` / `MQN_RXN=3`, interleaved, two rounds (unsloth/Qwen3-8B-GGUF).
