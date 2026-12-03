# Benchmarks section 158.8 (#470): Q8_0 single rows on Vulkan, int-dot with one q / k / v launch (mmvq_multi), RTX 4090

- `run.sh`: the benchmark loop (order of the three forms rotates per round). `raw/<model>_ri{0,4}_<form>_r<round>.txt`: BatchBench,
  `multi` = int-dot with the multi-output q / k / v launch (default), `sep` = int-dot with separate launches
  (`SHARPLIGHT_INTDOT_MULTI_MATVEC=0`, the §158.7 form), `f32` = `--exact-q8 1`; `ri` = `SHARPLIGHT_ROW_INVARIANT`.
  `raw/<model>_prof_ri4_{multi,sep}.txt`: profiled.
- Run on GPU 0 of fedora-ws, which drives a desktop session (§158.7 used the display-less GPU 1), at `main` `0f2dce5e` + this branch.
- `tests/`: test summaries.
