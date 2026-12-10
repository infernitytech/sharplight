# #2769: grouped NVFP4 expert GEMMs at batched decode (docs/benchmarks/2769.md)

- `harness/`: `gemm_fp4_native.cu`'s `F4_MOE` form with Qwen4-35B-A3B's expert shapes at 16-64 tokens (`build.sh <name> dual|down BM BN WM WN
  STAGES MINB`, then `out/bin_<name> [iters] [seed]`; environment `ROUTE=uniform|subset|lognormal`, `D`, `SIGMA`, `TOK`, `LAYERS`, `HIST`).
  Needs nvcc of CUDA 13.x (`NVCC`, default `~/.local/cuda-13.2/bin/nvcc`); `out/` is build output.
- `flashinfer/fi_moe.py`: FlashInfer's `cutlass_fused_moe` (vLLM 0.33.0's FLASHINFER_CUTLASS NVFP4 backend) at the same routings, timed by
  the torch profiler. Run with `~/.venvs/vllm/bin/python -I` after sourcing sharplight-server's `bench/s1452/jit_env.sh`.
