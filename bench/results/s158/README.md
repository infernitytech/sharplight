# §158 raw data (#157): Q8_0 single rows on the int-dot matvec

Qwen3-8B Q8_0 (unsloth/Qwen3-8B-GGUF), CUDA, RTX PRO 4500 Blackwell; GPU shared with another project's training job (step times noisy,
compare per-launch minima). See docs/benchmarks.md §158.

* `prof_ri4_{new,exact}_{1,2}.txt`: `SHARPLIGHT_ROW_INVARIANT=4 BatchBench --sizes 1,2,3,4 --profile 1,4`; `new` = Q8_0 single rows on
  the int-dot matvec (made before the per-provider default; now `--exact-q8 0`), `exact` = f32 matvec (`--exact-q8 1`, CUDA's default).
* `step_{new,exact}_N.txt`, `step_ri4_*`: step times (sizes 1,2,4 / 2,4 with row invariance 4), 300 steps, interleaved runs.
