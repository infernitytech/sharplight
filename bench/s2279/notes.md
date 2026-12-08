## #2279.1 What changed

mlx-lm stores affine 8-bit weights in groups of 64: 64 codes of one byte plus a scale and a bias, 8.5 bits per weight. Sharplight had
no block type with 8-bit codes and a per-block offset, so `HfMlxWeights` decoded these weights to BF16: 16 bits per weight, twice the
file. Since #2279 they load as `q8_1_g64` ({ f16 d; f16 m; u8 q[64] }, 68 bytes per 64 values, value = q * d + m), the file's bytes
regrouped, and the values are `mlx.core.dequantize`'s bit for bit (`QuantizedImportTests` / `QuantizedFormatsImportTests` on the tiny
8-bit and 6-bit checkpoints; a code times an f16 or bf16 scale is exact in f32, so the sum is rounded once, as in MLX).

mlx-lm writes scales and biases in the weights' dtype, BF16 in these files, and a BF16 scale below f16's normal range (6.1e-5) is
usually no f16 value. 5 weights of Qwen3-4B-8bit and 7 of Qwen3-8B-8bit (0.9 GB of codes) have such scales; they take `q8_1b_g64`,
the same block with a bf16 scale and offset, instead of falling back to BF16 as a whole (with only the f16 form the 8B file loaded
as 9.57 GB and its 16K point ran past the 14 GB wired limit of `mem_guard.py`).

A decode step at shallow depth is weight GEMVs that stream every weight byte once, so the step follows the bytes. The kernels are the
generic ones (`matvec_sk` and its dual / multi forms for single rows, `gemm_sg` for prompts) with a `load8` for the block. On the M6
the single-row step is at the DRAM rate with them: Qwen3-1.7B 1.72 GiB in 13.3 ms per step = 139 GB/s (the BF16 weights: 3.22 GiB in
23.4 ms = 148 GB/s). A matvec step of 16 codes per thread behind one scale load measured the same (73.6-73.9 against 70.1-74.9 tok/s
best of 3 at a load average of 14) and was not kept.

| | BF16 (before, `SHARPLIGHT_MLX_Q8=0`) | `q8_1_g64` |
|---|---:|---:|
| Qwen3-1.7B loaded weights | 3.44 GB | 1.83 GB |
| Qwen3-1.7B weights + state on the GPU | 3.22 GiB | 1.72 GiB |
| Qwen3-1.7B GPU ms per decode step at depth 0, best | 23.38 | 13.28 |
| Qwen3-4B loaded weights | 8.05 GB | 4.27 GB |
| Qwen3-8B loaded weights | 16.2 GB (not loaded) | 8.70 GB (8.12 GiB on the GPU) |
| gemma-4-e4b-it loaded weights | 16.6 GB (not loaded) | 8.27 GB (7.39 GiB on the GPU) |

## #2279.2 Against #2236

Decode, tok/s, Sharplight / mlx-lm on the same file at depth 0 / 4K / 16K (#2236 → this run; each cell the faster of two passes):

| Model | #2236 Sharplight (BF16) | #2236 ratio | this run Sharplight | this run mlx-lm | this run ratio |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 42.0 / 37.0 / 27.2 | 0.57x / 0.63x / 0.74x | 76.8 / 61.6 / 38.6 | 73.5 / 59.0 / 37.1 | 1.04x / 1.04x / 1.04x |
| Qwen3-4B | 18.1 / 16.8 / 13.8 | 0.59x / 0.62x / 0.69x | 32.8 / 29.2 / 21.0 | 31.3 / 27.3 / 20.1 | 1.05x / 1.07x / 1.04x |
| Qwen3-8B | not loadable | | 17.9 / 15.6 / 12.8 | 16.8 / 15.1 / 8.6 | 1.06x / 1.03x / 1.49x |
| Gemma 4 E4B | not loadable | | 28.3 / 27.6 / 25.8 | 26.8 / 25.8 / 23.4 | 1.05x / 1.07x / 1.10x |

- Decode is at or above mlx-lm in all 12 cells. The Qwen3-8B cells at depth are not engine-against-engine numbers: the 8.7 GB file
  leaves the 16 GB machine at memory pressure level 2 (Sharplight) to 4 (mlx-lm), and mlx-lm's two passes swapped out 17M and 28M
  pages and took 33 and 51 minutes (Sharplight's: 0.8M and 2.6M pages, 6 and 7 minutes); its 4K and 16K cells differ by 1.4-2x
  between its passes. Sharplight's peak wired memory on that file is 13.0 GiB at 16K (mlx-lm 12.7), under the guard's 14,000 MB.
- Qwen3-4B no longer swaps: #2236's BF16 run held 10 GB with 7.7 GB in the compressor and swapped out 212K pages; here the model is
  4.0 GiB on the GPU, peak wired memory over all points is 8.8 GiB and 160 pages were swapped out (mlx-lm: 10.5 GiB, 160K pages).
- Prefill of 512 tokens stays ahead (1.32x / 1.36x / 1.30x / 1.51x; #2236 with BF16 prompt GEMMs: 1.24x / 1.29x on the first two).
  The cells below mlx-lm are the 16K prefills of Qwen3-1.7B and 4B (0.96x / 0.88x), the prompt-attention gap of #2277 / #2318
  (#2236: 0.83x / 0.78x).
- Perplexity is unchanged: 15.328 / 12.705 against 15.327 / 12.705 as BF16 in #2236 (mlx-lm 15.340 / 12.740); Qwen3-8B 9.323
  (mlx-lm 9.344), Gemma 4 E4B 63.18 (mlx-lm 63.26; `--chunk 1024`, #2236).

Not measured here: 6-bit MLX files (the tiny checkpoint's values are checked; they take the same block at 8.5 bits per weight, their
files have 6.5), the CPU provider (dequantize + f32 dot, no integer-dot decoder for these types) and the other GPU providers (the
types run on their generic kernels; `QuantFormatTests` ran on Metal only on this machine).
