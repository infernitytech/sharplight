# Section 239 raw results (#190)

RTX PRO 4500 Blackwell (GPU 1 of 68a2a82ba96a), CUDA provider only (the Vulkan ICD does not initialize in this container).

* `sweep.sh <provider> <rounds> "<types>" [ENV=value ...]`: base vs `SHARPLIGHT_GEMM_MACROS=GEMM_FETCH_ALWAYS=1`, minimum µs per
  gemm_cm2 launch (T = 512, 4 weight copies) for the §139 shapes; prints `round variant type shape us`. Run before the lowering
  rule existed (base = conditional prefetch everywhere).
* `cuda_default.txt`: q6_k / mxfp4 (their default CUDA prefill kernel is gemm_cm2), 3 rounds.
* `cuda_forced.txt`: q4_k with `SHARPLIGHT_NATIVE_MMQ=0 SHARPLIGHT_MMQ=0`, 3 rounds (f16 / bf16 run gemm_f16_native on CUDA: no lines).
* `cuda_splitk.txt`: split-K shapes [14336 → 1024], [17408 → 2048], [8192 → 2048], q4_k / mxfp4 / q6_k, one run, whole profile lines.
* `cuda_mxfp4_forms.txt`: mxfp4, two rounds, with and without `SHARPLIGHT_BENCH_DUAL=1` (the dual path did not engage).
* `cuda_after.txt`: mxfp4 / q6_k with the rule (`GraphLowerer.FetchAlways`) and no extra macros.
* `sass_kloop_5120x17408.txt`: K loops of the 128-token tile's SASS at [5120 → 17408] per format, base and unconditional
  (`sass_loop.py` over `cuobjdump -sass` of `ptxas -arch=sm_120` output of the `SHARPLIGHT_CUDA_DUMP_SOURCE` PTX).
