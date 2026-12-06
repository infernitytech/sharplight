# #1899 harnesses and raw data (docs/benchmarks/1899.md)

Every isolated number is NVML energy and µs per launch over ~8 s of back-to-back launches held at the 300 W cap (`cap.sh`), 15 s pause
between arms, arms alternating. nvcc 13.2 (`~/.local/cuda-13.2`, `-ccbin g++-15`), FlashInfer / vLLM from `~/.venvs/vllm`
(`source fienv.sh` first: FlashInfer's JIT env as bench/s1251_matrix.sh sets it).

- `fp4/`: #1564's FP4 harness (`main.cu`, `wrap_g.cu`, `wrap_q.cu`, `epi.h`, `build.sh`; `wrap_g.cu` now sets `p.res = y` under `F4_RES`).
  - `mk.sh <name> "<flags>"`: dual gate / up [5120 → 17408] x 2 with the FP4 row store (`F4_QOUT`, 256 x 128, 2 x 4 warps) and down
    [17408 → 5120] (256 x 128, 4 x 2 warps), as the engine compiles them at 2,048 / 8,192 rows (`step/macros2048.txt`).
  - `fi_cap.py rows gu,gu+act,act,dn`: FlashInfer's CUTLASS sm120 FP4 GEMM at its autotuned tactic (printed), alone and followed by vLLM's
    `silu_and_mul_nvfp4_quant`. `fi_tactics.py` / `fi_mm_fp4.py`: #1340's.
  - `rounds.sh` → `cap.txt`: ours against CUTLASS, two rounds at 2,048 and 8,192 rows.
  - `kern.cu` = gemm_fp4_native.cu + #1564's `experiments.patch` + `abl_nomma.patch` (`EXP_NOMMA`); `ablate.sh` → `ablate.txt`.
- `fp8/`: #1341's FP8 harness (`main.cu` sets `P.res = dy` under `F8N_RES`; `build.sh` XCAP default 8192).
  - `engine.sh <prefix> [flags]`: the five FP8 prompt GEMMs in the engine's forms (in MULTI 2 with f32 / bf16 members, q / k / v MULTI 3,
    o and down with the in-place residual add, all `F8N_WIDE`; the dual gate / up with E4M3 rows). `e_*` = this checkout,
    `f_*` = with `ldcg.patch` (the `__ldcg` activation-scale load, §1899.4, not kept:
    `patch -o k_cg.cu <src>/gemm_fp8_tma.cu ldcg.patch && ./engine.sh f '-DKERNEL_SRC="k_cg.cu"'`).
  - `vllm_scaled_mm.py` (`SEC=` seconds held): vLLM's `cutlass_scaled_mm` (per-token / per-channel, bf16 out).
  - `rounds.sh` → `cap.txt`, `whatif.sh` → `whatif.txt` (output formats), `abl/ablate.sh` → `abl/ablate.txt` (`abl/mkabl.py`, updated for
    the current kernel: `scaleBars`, #1636's predicated `live` stores).
- `step/profile2048.txt`: BatchBench `--mixed 0+2048x1 --profile 0` (back-to-back launches, #1721); `step/macros2048.txt`: the macros of every
  `gemm_fp4_native` / `gemm_fp8_tma` kernel that step compiles (`SHARPLIGHT_COMPILATION_CACHE=off SHARPLIGHT_CUDA_DUMP_SOURCE=dir`).
- `vs_vllm/`: `bench/s1292/run.sh cuda`, MODELS=qwen27b ROWS=nvfp4 ENGINES="vllm sharplight-cuda".
