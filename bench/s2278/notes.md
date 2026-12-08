## #2278.1 What changed

mlx-lm stores affine 4-bit weights in groups of 64: 64 codes of 4 bits plus an f16 scale and an f16 bias, 4.5 bits per weight. Sharplight
read them as `q4_1`, whose blocks hold 32 codes, so every group's scale and bias were stored twice (5.0 bits per weight). Since #2278
they load as `q4_1_g64` ({ f16 d; f16 m; u8 qs[32] }: two 32-code runs laid out like `q4_1`'s under one scale and offset), the same
values bit for bit (`QuantizedImportTests`, against `mlx.core.dequantize`).

A decode step at shallow depth is weight GEMVs that stream every weight byte once (94 % of the GPU time on Qwen3-1.7B, #2236.1), so the
step follows the bytes. The Metal kernels are the ones `q4_1` used (`matvec_sk` and its dual / multi forms for single rows, `gemm_sg` for
prompts), with a `load8` for the wider block.

| | `q4_1` (before) | `q4_1_g64` |
|---|---:|---:|
| Qwen3-1.7B weights + state on the GPU | 1.06 GiB | 0.96 GiB |
| Qwen3-1.7B decode at depth 0, tok/s (same binary, `SHARPLIGHT_MLX_G64=0` / default, mean of 3 runs, second of two rotations) | 123.4 | 135.9 |
| Qwen3-1.7B GPU ms per step, best | 7.80 | 7.05 |
| Qwen3-1.7B decode after a 512-token prompt, tok/s | 114.2 | 128.4 |
| Qwen3-1.7B pp512, tok/s | 5,273 | 5,333 |

## #2278.2 Against #2236

Decode at depth 0, tok/s, Sharplight / mlx-lm on the same file (#2236 → this run):

| Model | #2236 (`q4_1`) | this run (`q4_1_g64`) |
|---|---:|---:|
| Qwen3-1.7B | 123.5 / 131.1 (0.94x) | 136 / 130 (1.05x) |
| Qwen3-4B | 54.8 / 57.6 (0.95x) | 59.5 / 56.7 (1.05x) |
| Qwen3-8B | 29.2 / 32.0 (0.91x) | 32.9 / 26.8 (1.23x) |
| Qwen3-8B at depth 16K | 18.0 / 19.3 (0.93x) | 19.0 / 19.1 (1.00x) |

- mlx-lm's Qwen3-8B decode was slower in this run than in #2236 (26.8 against 32.0 tok/s at depth 0, 21.8 against 25.6 at 4K):
  the machine was busier (load average up to 28 from other slots' test suites). Against mlx-lm's #2236 number Sharplight's 32.9 is 1.03x.
  Sharplight's own gain on that model is 29.2 → 32.9 (+13 %).
- Prefill of 512 tokens stays ahead: 1.22x / 1.14x / 1.16x (#2236: 1.09-1.19x).
- The three cells left below 0.95x are the 16K prefills (0.90-0.93x), the prompt-attention gap #2277 worked on (#2236, before it: 0.79-0.83x on these files).
- Perplexity is unchanged (Qwen3-1.7B 17.898, mlx-lm 17.921), as the values are.

Not measured here: Gemma 4 E4B's MLX 4-bit file (loads since #2280 and takes the same path), the CPU provider (decode + dot instead
of `q4_1`'s fused dots, #2353) and the other GPU providers (the format runs on their generic kernels; no MLX checkpoint was timed there).
