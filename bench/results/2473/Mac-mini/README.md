Raw results of #2473 (docs/benchmarks/2473.md), Mac mini M6, 2026-12-08, mlx-community/Qwen3-4B-4bit. Tools: bench/s2473, bench/s2465.

- `ab_<depth>.md` / `.log`: `ab.py <model> <depth> 3` with four arms (the table and the rounds in run order): `before`
  (`SHARPLIGHT_MTL_MV_G64_SUB=2`, the step of #2465), `unorm` (the default now), `2 rows` (`MV_G64_SUB=2` with
  `SHARPLIGHT_ATTN_DECODE_MACROS=DEC_R=2`), `unorm, 2 rows`. `ab2_4096.*`: the depth-4,096 cell again with two arms (the `before` watts
  of the first run spread 8.6-10.1 W).
- `levers_ab_0.md`: `ab.py` at depth 0 of the matvec forms (`sums` = `MV_G64_SUB=2`, `bytes` = a `uchar4` conversion, `unorm`, and
  `unorm` with 5 / 4 SIMD-groups per row for K < 4,096). `rows_ab_16384.md`: `DEC_R` 1 / 2 / 4 at depth 16,384 with `MV_G64_SUB=2`.
- `attention_r<n>.txt` / `.out`: `bench/s2473/attention.sh` at 16,384 and 4,096 keys with `DEC_R=<n>`; `attention_wave.txt`: with
  `SHARPLIGHT_ATTN_DECODE_CFG=<target>,128,64` (workgroups the split count aims for; 48 is the default wave).
- `classes_sub2.*` / `classes_sub3.*`: `bench/s2465/classes.sh` on the kernels dumped with `MV_G64_SUB=2` and with the default (3).
- `ppl_sub2.txt` / `ppl_sub3.txt`: `PplBench --seq 512 --chunk 1 --tokens 1024` on wikitext-2 (test).
- `mlx_decode.out`: `bench/s2445/mlx_decode.py --tg 0,4096,16384 --power`, same session.
- `levers.txt`: the single runs of the forms that were not kept, the per-launch profile and the logit comparison.
