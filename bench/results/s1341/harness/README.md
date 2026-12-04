# #1341 harness (docs/benchmarks/1341.md)

`main.cu` compiles `gemm_fp8_tma.cu` (or `KERNEL_SRC`) with the shape's macros (`build.sh name K N [-D...]`; defaults F8N_BLOCK_SCALED=1,
F8N_WG=1, XCAP=4096, `sm_120f`), on synthetic operands in the kernel's layouts: Gaussian activations quantized per 128 values with
power-of-two scales (as quantize_fp8 with E4M3_UE8M0) plus the dense scale copy, per-channel weights (one non-power-of-two scale per row,
#1339's kept rows) in the 128-row groups (`UNIFORM=1`: random codes). Prints the output hash (bit identity across variants), a check of 64
rows against a double-precision CPU product (`NOCHECK=1` skips it), the cold best µs (L2 flushed) and the sustained µs and NVML energy
per launch over `SUSN` back-to-back launches after 200 warm-up launches at the cap. nvcc 13.2 (`~/.local/cuda-13.2`), `-ccbin g++-15`.

- `shapes.sh <prefix> [-D...]`: the Qwen3.8-27B FP8 shapes (in = MULTI 2 with bf16 stores, qkv = MULTI 3, o, dn, gu = DUAL + QOUT).
- `sweep.sh` → `sweep.txt`: 128 x 128 (`base_*`) against 256 x 128 (`w_*`, F8N_WIDE) at 384-4,096 rows, two rounds.
- `vs_vllm.sh` → `vs_vllm.txt`: both against vLLM 0.33.0's `cutlass_scaled_mm` (`vllm_scaled_mm.py`, per-token / per-channel scales,
  bf16 out) at 2,048 rows, alternating, three rounds.
- `abl/ablate.sh` → `abl/ablate.txt`: the energy split by ablation (`abl/mkabl.py` writes the ablated kernel copy).
- `vllm_kernel_name.py` → `kernel_name.txt`: the CUTLASS kernel vLLM runs (torch profiler), decoded there.
