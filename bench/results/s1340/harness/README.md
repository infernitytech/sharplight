# #1340 harness (docs/benchmarks/1340.md)

The s1268 harness (`main.cu`, `wrap_g.cu`, `wrap_q.cu`, `epi.h`, `build.sh`) with `F4_QOUT` support (the dual gate / up storing FP4 rows),
NVML energy per launch, power and SM clock over the sustained loop (`SUSN` launches back to back), and the output hash (with `F4_QOUT`
also the group scales). nvcc 12.8+ (here `~/.local/cuda-13.2`), `-ccbin g++-15` on fedora-blackwell.

- `sweep.sh` → `sweep.txt`: main (128 x 128, one copy warp) / wg (`F4_WG`) / 256 (256 x 128, `F4_WG`) at 512-4,096 rows, Qwen3.8-27B MLP shapes.
- `sweep64.txt`: the 64 x 128 tile (65-192 rows) with and without `F4_WG`.
- `xsweep.sh` → `xsweep.txt`: bit-exactness of the three tiles over NVFP4 / NVFP4_GS, block / planar, single / dual / dual + F4_QOUT, partial tiles.
- `fi_mm_fp4.py` (`TUNE=1`: FlashInfer's autotuner first, as vLLM's warm-up) and `fi_tactics.py` → `fi_tactics.txt`: FlashInfer's CUTLASS
  sm120 FP4 GEMM at the same shapes, every tactic (vLLM's venv; env of docs/benchmarks.md section 392 for FlashInfer's JIT).
- `abl/ablate.sh` → `abl/ablate.txt`: the energy split of the down GEMM by ablation (`abl/gemm_fp4_abl.patch` on gemm_fp4_native.cu).
