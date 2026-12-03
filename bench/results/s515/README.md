# Section 347 raw results (#515)

RTX 4090 (fedora-ws GPU 1), CUDA and Vulkan (`VKDEV=1`).

* `ab.sh <provider> <rounds> "<types>" [ENV=value ...]`: gemm_cm2 cond (`SHARPLIGHT_GEMM_MACROS=GEMM_FETCH_ALWAYS=0`) vs always (`=1`), ABBA
  per format and round, the §139 and §241.3 shapes in one process each (uses `../s190/sweep.sh`, which now takes `VARIANTS`, `SHAPES`, `VKDEV`).
* `summarize.py <files>`: median over rounds of each round's always / cond, min per variant, per-round ratios.
* `cuda_mxfp4.txt`, `cuda_forced.txt` (q4_k / q6_k with `SHARPLIGHT_NATIVE_MMQ=0 SHARPLIGHT_MMQ=0`), `vulkan.txt`: 3 rounds each.
* `first_pass/`: base / cond / always medians per variant (sweep.sh), before the drift was found (section 347.1); not used for the rule.
