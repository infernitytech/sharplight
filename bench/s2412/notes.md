## #2412.1 A/B: `q6_1_g64` against `q8_1_g64` on the same file

Sharplight on the same 6-bit file, read as `q6_1_g64` (the default since #2409: 52 bytes per 64 values, 6.5 bits per weight, the
file's size) and as `q8_1_g64` (`SHARPLIGHT_MLX_Q6=0`, #2279's read: 68 bytes, 8.5 bits per weight). Per model the `q8_1_g64` passes
ran right after the `q6_1_g64` and mlx-lm ones (`bench/s2412/run.sh`; results in `q6/` and `q8/`); tok/s, the faster of two passes
(`bench/s2412/ab.py`):

| Model | Point | `q6_1_g64` | `q8_1_g64` | q6 / q8 | mlx-lm | q6 / mlx-lm | q8 / mlx-lm |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | decode, depth 0 | 42.9 | 33.5 | 1.28x | 39.5 | 1.09x | 0.85x |
| Qwen3-4B | decode, depth 4K | 36.2 | 29.2 | 1.24x | 33.2 | 1.09x | 0.88x |
| Qwen3-4B | decode, depth 16K | 24.9 | 21.3 | 1.17x | 23.2 | 1.07x | 0.92x |
| Qwen3-4B | prefill 512 | 2,128 | 2,198 | 0.97x | 1,690 | 1.26x | 1.30x |
| Qwen3-4B | prefill 4K | 1,964 | 1,976 | 0.99x | 1,793 | 1.09x | 1.10x |
| Qwen3-4B | prefill 16K | 1,275 | 1,276 | 1.00x | 1,236 | 1.03x | 1.03x |
| Qwen3-8B | decode, depth 0 | 23.2 | 18.1 | 1.28x | 21.4 | 1.08x | 0.84x |
| Qwen3-8B | decode, depth 4K | 21.1 | 16.8 | 1.26x | 19.5 | 1.08x | 0.86x |
| Qwen3-8B | decode, depth 16K | 16.6 | 13.8 | 1.20x | 15.5 | 1.07x | 0.89x |
| Qwen3-8B | prefill 512 | 1,157 | 1,187 | 0.97x | 936 | 1.24x | 1.27x |
| Qwen3-8B | prefill 4K | 1,102 | 1,104 | 1.00x | 1,016 | 1.08x | 1.09x |
| Qwen3-8B | prefill 16K | 829 | 816 | 1.02x | 801 | 1.03x | 1.02x |

| | `q6_1_g64` | `q8_1_g64` | ratio |
|---|---:|---:|---:|
| Qwen3-4B loaded weights | 3.27 GB | 4.27 GB | 0.77 |
| Qwen3-4B weights + state on the GPU | 3.06 GiB | 4.00 GiB | 0.77 |
| Qwen3-4B GPU ms per decode step at depth 0, best (pass 1 / 2) | 22.85 / 22.78 | 29.36 / 29.46 | 0.78 |
| Qwen3-4B bytes on the GPU per step time | 144 GB/s | 146 GB/s | |
| Qwen3-4B peak wired memory, 16K point | 7.7 GiB | 9.1 GiB | |
| Qwen3-8B loaded weights | 6.85 GB | 8.70 GB | 0.79 |
| Qwen3-8B weights + state on the GPU | 6.40 GiB | 8.12 GiB | 0.79 |
| Qwen3-8B GPU ms per decode step at depth 0, best (pass 1 / 2) | 42.65 / 42.45 | 54.65 / 54.62 | 0.78 |
| Qwen3-8B bytes on the GPU per step time | 162 GB/s | 160 GB/s | |
| Qwen3-8B peak wired memory, 16K point | 11.1 GiB | 12.8 GiB | |

- **Decode follows the bytes**, as #2409 expected: 1.28x per step at depth 0 for 23 % (4B) / 21 % (8B) fewer bytes, 1.17-1.26x at
  depth, where attention over the cache takes a growing share of the step. Read as `q8_1_g64` the 6-bit files decode at 0.84-0.92x of
  mlx-lm (which keeps them at 6.5 bits); as `q6_1_g64` at 1.07-1.09x in all six cells.
- **Still at the DRAM rate.** Weights + state on the GPU over the step time is the same for both readings (144 / 146 GB/s on the 4B,
  162 / 160 GB/s on the 8B; #2279.1 measured 139 GB/s for Qwen3-1.7B as `q8_1_g64` and 148 GB/s as BF16 the same way). The generic
  `load8_q6_1_g64` (two aligned 8-byte reads per 8 codes) costs the single-row matvec nothing measurable, so there is no
  Metal-specialised matvec step to add.
- **Prompt GEMMs lose 3 % at 512 tokens and nothing at 4K / 16K** (0.97x / 0.99-1.00x / 1.00-1.02x): unpacking the codes costs a
  little where the weight GEMMs are most of the pass; at depth, attention dominates. Against 1.17-1.28x on every decode step this is
  no reason to drop the type.
- **Same values**: wikitext-2 perplexity is the same to the last printed digit in both readings (12.8940 and 9.3312, mean NLL
  2.55676 and 2.23336; mlx-lm 12.915 and 9.340), and the greedy chat answers (48 tokens) are byte-identical.
- **Memory**: 1.4 GiB (4B) and 1.7 GiB (8B) less wired memory at the 16K point. The 8B file as `q8_1_g64` peaks at 12.8 GiB on the
  16 GB machine, as `q6_1_g64` at 11.1 GiB (mlx-lm: 12.3 GiB, pressure level 2 and 17,856 pages swapped out in its first pass; no
  timed Sharplight run left pressure level 1, the `q8_1_g64` perplexity run of the 8B reached level 2).

**Decision: `q6_1_g64` stays the read of MLX 6-bit weights**; `SHARPLIGHT_MLX_Q6=0` remains for A/B runs.

## #2412.2 Format-72 kernels on Metal

`QuantFormatTests` on the Metal provider (`SHARPLIGHT_TEST_PROVIDER=metal dotnet run --project tests/Sharplight.Vulkan.Tests -c Release
-- -class Sharplight.Vulkan.Tests.QuantFormatTests`, Apple M6): 238 of 238 pass, among them the eight `q6_1_g64` cases (Gemm,
MatMulFewTokens, MatVec, SplitKMatVec single and dual, Gather, MatMulIdGrouped, MatMulIdFewItems). #2409 had run them on Vulkan
(llvmpipe) only. Not run here: CUDA and WebGPU (the nightly's `QuantFormatTests`).
