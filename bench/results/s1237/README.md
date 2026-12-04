# #1237: FP4 decode GEMM tiles at 17-64 rows (docs/benchmarks.md section 369)

RTX 5090 (170 SMs, 575 W), CUDA 13.2, 2026-12-03. `main` = 9d2e68b3b, `branch` = issue-1237. Checkpoint `nvidia/Qwen3-8B-FP4` (NVFP4_GS,
stored planar since #1188).

* `harness/`: isolated timing of `gemm_fp4_native.cu`, extended from `bench/results/s1176/harness`: `F4_WP` (planar weights, default 1),
  `MULTI` (q / k / v: `MULTI=3 O1=4096 O2=5120`), and a weight ring of at least 384 MB (`COPIES`) so even the 9 MB o projection streams
  from DRAM past the 5090's 96 MB L2. `k.cu`: a copy of `src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu` (main) next to it (not committed).
  `./sweep.sh k.cu <T> <BM> <BN> <WM> <WN> <STAGES> <MINB>` (env KK, NN, DUAL, GS, WP, MULTI, O1, O2; nvcc 12.8+ on PATH, `CCBIN` for a
  host compiler); `grid.py k.cu <out.csv> [gateup o down qkv]` builds every feasible tile in parallel and times it at 17 / 24 / 32 and
  40 / 48 / 64 rows (`FEW_T=1`: 24 / 32 / 40 / 64, `FEW_MINB=1`: blocks per SM 1 and the shared-memory fit only);
  `analyze.py gateup.csv nondual.csv` ranks them. `gateup.csv` / `nondual.csv`: the sweep (shape, T, BM, BN, WM, WN, stages, minB, µs).
* `batchbench/`: `run.sh <main checkout> <branch checkout> <model> [rounds]`, BatchBench decode steps at 24 / 32 / 64 rows with a profile,
  builds alternated (`{main,branch}_<rows>_<round>.txt`).
* `serve_8b/`: `bench/results/s1159/ab2.sh` (bench/s16_serve.sh, 32 and 64 streams, 2 rounds per pass), builds alternated.
