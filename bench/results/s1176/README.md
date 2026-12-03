# #1176: FP4 decode GEMM tiles (docs/benchmarks.md section 355)

RTX PRO 6000 Blackwell Max-Q (fedora-blackwell), 2026-12-03. `main` = fa70a01ed, `branch` = issue-1176.

* `harness/`: isolated timing of `gemm_fp4_native.cu`. `bench.cu` includes the kernel file given as KFILE (copy
  `src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu`, or an older revision via `git show <commit>:...`, next to it) and times it back
  to back over 8 copies of the weights (no L2 reuse; min of 3 x 2,000 launches). `PAD=<bytes>` adds dynamic shared memory (forces fewer
  blocks per SM). Needs nvcc 12.8+ and a host compiler it accepts (`-ccbin g++-15` on Fedora 44).
  `./sweep.sh <kernel.cu> <T> <BN> <WN> <STAGES> <MINB> [GS]` (env BM (16), WM (1), KK (4096), NN (12288), DUAL (1)).
* `batchbench/`: BatchBench on Qwen3-8B-NVFP4, builds alternated. `{main,branch}_{1,2,3}`: 16-row decode
  (`--slots 16 --ctx 512 --depth 300 --sizes 16 --modes greedy --reps 40 --text --profile 16 --profile-mode greedy`); `*_12_*` the same at
  12 rows; `*_prompt_*` the 2,048-row prompt step (`--slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8`).
* `serve_8b/`: `bench/results/s1159/ab2.sh` (bench/s16_serve.sh, Qwen3-8B-NVFP4, 16 streams, 2 rounds per pass), builds alternated.
