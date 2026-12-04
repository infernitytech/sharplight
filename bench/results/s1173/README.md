# #1173 (docs/benchmarks/1173.md): single rows on Vulkan with the down projection's q8_1 row written by the dual gate / up int-dot matvec, RTX 4090

- `run.sh`: the benchmark loop for Qwen3-8B / 14B Q8_0 and Qwen3-8B Q4_K_M (order of the forms rotates per round).
  `raw/<model>_<form>_r<round>.txt`: BatchBench, `y8` = this change (default), `quant` = `SHARPLIGHT_MMVQ_Y8=0`, `f32` = `--exact-q8 1`.
  `raw/<model>_prof_{y8,quant}.txt`: profiled. The Qwen3-0.6B files were run by hand with the same arguments (`y8` / `quant` alternating).
- Run on GPU 1 of fedora-ws (no display), `main` 0b132cc3 + branch issue-1173.
