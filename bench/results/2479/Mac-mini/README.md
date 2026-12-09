Raw results of #2479 (docs/benchmarks/2479.md), Mac mini M6, 2026-12-09, mlx-community/Qwen3-4B-4bit unless noted. Tools: bench/s2465,
bench/s2473.

- `ab_<depth>.md` / `.log`: `QUIET=85 ab.py <model> <depth> 5` with three arms: `before` (`SHARPLIGHT_ATTN_DECODE_MACROS=DEC_LONG_R=1`,
  the one-row kernel), `now` (at the time of these runs the long form from 2,048 keys per range: the one-row loop at depth 0 / 4,096 /
  8,192, the long form at 16,384), `all` (`DEC_LONG_KEYS=0`: the long form in every range of 16 keys or more; from 512 keys per range,
  i.e. at depth 4,096 / 8,192 / 16,384, this is what the final threshold runs). Other slots' builds ran during some rounds (tok/s 23-27
  at 16,384: rounds 0 and 1 of `now`, 0 and 4 of `all`; one round each at 4,096 and 8,192).
- `final_ab_3072.*` / `final_ab_4096.*`: `before` against the final default (long form from 512 keys per range), 5 rounds.
- `attention_before.txt` / `attention_now.txt`: `bench/s2473/attention.sh` at 16,384 / 8,192 / 4,096 / 3,072 / 1,024 keys, two runs
  (columns: ms per launch, GB/s over the K / V bytes, GPU idle ms, W, active, state).
- `profile.txt`: the per-launch profiles behind section 1 (why two-row batches cost time in short ranges).
- `ppl_compare.txt`: `PplBench --chunk 1 --seq 1024 --tokens 1024 --dump` with `DEC_LONG_R=1` against `DEC_LONG_KEYS=0`, `--compare`.
- `rows8.txt`: `PplBench --chunk 8 --seq 12288 --tokens 12288 --prefill-only` (8-row decode steps to depth 12,288), wall ms per step by
  depth, two passes per form (pass 1 ran beside another slot's build).
- `smol_ab_4096.md`: SmolLM2-135M Q8_0 (head size 64) at depth 4,096, three arms as above (16 ranges of 256 keys: `now` is the one-row
  loop). `smol_long_4096.txt`: the same with `SHARPLIGHT_ATTN_DECODE_CFG=12,128,64` (4 ranges of 1,024 keys), `before` against the default.
