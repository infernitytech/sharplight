# #1387 harness (docs/benchmarks/1387.md)

`main.cu` compiles `gemm_mmq_native.cu` (or `KERNEL_SRC`) with one shape's macros (`build.sh name K N [-D...]`; defaults MQN_FMT=61
(Q4Z_G32), MQN_RAW=1, MQN_BM=128, MQN_SKIP=0, `sm_120`), on synthetic operands in the kernel's layouts: q8_1 activation rows of Gaussian
values ([K int8][K/32 float2 (d, d * sum q)], as quantize_q8_1) and Q4Z_G32 rows (random codes, f16 scales, random integer zero points
0..15, as AWQ / compressed-tensors). Prints the output hash (bit identity across variants), a check of sampled outputs against a
double-precision CPU product (single form; `NOCHECK=1` skips it; the dual form with `MQN_Y8=2` stores q8_1 rows only, so its check
reads 1.0), the cold best µs (L2 flushed) and the sustained µs, NVML energy per launch, mean power and SM clock over `SUSN` back-to-back
launches after 300 warm-up launches at the cap. nvcc 13.2 (`~/.local/cuda-13.2`), `-ccbin g++-15`.

- `shapes.sh <prefix> [-D...]`: the Qwen3.8-27B AWQ-INT4 shapes at 2,048 rows (gu = dual gate / up [5120 → 17408] x 2 with the q8_1 rows
  for down, dn = [17408 → 5120], in = [5120 → 16384] (the linear-attention in-projection 10240 + 6144 as one product), o = [6144 → 5120],
  qkv = [5120 → 14336] (12288 + 1024 + 1024 as one product)).
- `marlin.py T K N [susn] [prof]`: vLLM 0.33.0's Marlin W4A16 GEMM (uint4 with zero points, group 32: vLLM's kernel for
  `cyankiwi/Qwen3.8-27B-AWQ-INT4`, `Marlin<..., 256, 4, 16, 4, false, 4, 2, false>` as in its step profile), bf16 activations, the
  same sustained loop and NVML energy (venv `~/.venvs/vllm`).
- `vs_marlin.sh` → `vs_marlin.txt`: main (`base_*`), `MQN_ZINT=1` (`z_*`) and Marlin per shape, alternating, two rounds.
- `ablate.txt`: the energy split of down by the kernel's debug macros (`MQN_DEBUG_NOX`: no copies after the first two steps,
  `MQN_DEBUG_NOEPI`: int32 sums added without scales; timing only, wrong results).
