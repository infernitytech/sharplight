# #1173 (docs/benchmarks/1173.md): q8_1 rows of the down projection's input written by the dual gate / up int-dot matvec, RTX 4090 (Vulkan)

- `run.sh`: the benchmark loop (order of the forms rotates per round). `raw/<model>_<form>_r<round>.txt`: BatchBench single-row steps,
  `q8` = default (dual matvec writes the q8_1 rows), `sep` = `SHARPLIGHT_INT_DOT_DUAL_Q8=0`, `f32` = `--exact-q8 1` (Q8_0 models).
  `raw/<model>_prof_<form>.txt`: profiled (`--profile 1`).
- Run on GPU 1 of fedora-ws (no desktop), base `85e5d81d8` + this branch.
