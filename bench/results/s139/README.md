# Section 139 raw results (#160)

RTX PRO 6000 Blackwell Max-Q, driver 610.57.04.

* `align_sweep.txt`: BenchTests.MatMulPrefill (T = 512, 4 weight copies, minimum µs per gemm_cm2 launch; for q8_0 / fp8 the
  numbers between the GEMMs are their reduce / conversion launches) for the shapes
  5120→17408, 17408→5120, 5120→6144, 4096→14336, 14336→4096, 4096→4096. A = main, D = this change (defaults), DX =
  `GEMM_X_ALIGN=1,GEMM_W_ALIGN=1`, D0 = `GEMM_X_ALIGN=0,GEMM_W_ALIGN=0` (K-quant / FP8 / MXFP4 weights aligned either way).
* `fetch_always_sweep.txt`: the same shapes, base vs. an unconditional prefetch in the K loop (`FETCH(0, more ? k0 + GBK : k0)`,
  not kept) on both providers (bf16 / f16 / q8_0 / fp8 on CUDA run other kernels, so those lines are empty).
* `prof/`: `SHARPLIGHT_VK_PROFILE=1` / `SHARPLIGHT_CUDA_PROFILE=1` of `sharplight <Mistral-7B Q4_K_M> --bench 512 --ctx 768 --batch 512`;
  `_multi_vk` with `SHARPLIGHT_MULTI_GEMM_VK_MIN_ROWS=256`.
* `mb.sh <provider> <types> <K,N;K,N> [ENV=value ...]`: the microbenchmark (`SHARPLIGHT_TEST_PROVIDER=cuda` works since #160).
