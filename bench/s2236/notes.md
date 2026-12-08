## #2236.1 Gap analysis

All 15 cells below 0.95x of the best engine are against mlx-lm; none is against llama.cpp. They have two causes, plus one cell
at the threshold. Profiles: `SHARPLIGHT_MTL_PROFILE=1 sharplight <model> --provider metal --bench N --batch 2048` (GPU time per
launch); mlx-lm's side: `bench/s2236/mlx_chunks.py` (prefill time per 2,048-token chunk by depth).

### Long prefills: prompt attention over a deep cache (10 cells, #2277)

pp4K and pp16K of the Qwen3 models at both bit widths, except Qwen3-8B 8-bit (0.74-0.95x of mlx-lm; 0.72-0.95x on the same
file), while pp512 is 1.09-1.29x of mlx-lm on the same file.

A 16,384-token prefill of Qwen3-1.7B (MLX 4-bit file, 28 layers, 16 heads x 128) in 8 passes of 2,048 rows:

| | Sharplight | mlx-lm |
|---|---:|---:|
| one pass at depth 0 | 424 ms (attention 51 ms) | 402 ms |
| added per 1,000 cached tokens, per pass | 52 ms | 31 ms |
| 16K total | 6,612 ms GPU: attention 3,394 (51 %), FFN GEMMs 1,412, other GEMMs 1,502, norms 192 | 5,063 ms: 8 x 402 + 1,844 for the depth |

- The depth-0 pass costs the same in both engines. The gap is the attention's cost per cached key: 2,986 ms against 1,844 ms for
  the depth-dependent part, 1.6x.
- Qwen3-4B (36 layers, 32 heads x 128) shows the same: mlx-lm 1,030 ms per pass + 79 ms per 1,000 cached tokens, Sharplight
  1,092 ms + 155-177 ms (from the wall time / from the profile, whose 16K sum of 21.4 s is above the 17.6 s wall time). Per layer, head
  and 1,000 keys: Sharplight 0.12-0.15 ms, mlx-lm 0.07 ms on both models.
- The weight format does not matter: Sharplight's Q4_K_M and Q8_0 rows have the same pp16K (2,409 / 2,465 on 1.7B).
- Decode at depth is not affected (tg16K 0.93-1.05x of the best engine): its attention is one row.

### Shallow decode on 4-bit files: bits per weight (4 cells, #2278)

tg0 on Qwen3-1.7B and Qwen3-8B (0.94x, 0.91x; Qwen3-4B is at 0.95x), tg0 and tg4K on Gemma 4 E4B (0.87x, 0.89x).

- A decode step at shallow depth is weight GEMVs: 94 % of the GPU time on Qwen3-1.7B at depth 1 (477 of 510 ms for 64 steps in
  the q / k / v, FFN and logits launches). They stream the weights once per token.
- MLX stores group-64 4-bit weights at 4.5 bits per weight. Sharplight reads them as `q4_1` (blocks of 32: 5.0 bits) and uploads
  1.08 GB for the 0.97 GB file (Qwen3-4B: 2.51 vs 2.26 GB): 11 % more bytes per token. Per byte Sharplight is ahead (135 vs
  127 GB/s on Qwen3-1.7B).
- Gemma 4 E4B: Sharplight's 4-bit file is the Q4_K_M GGUF (q4_k with q6_k tensors, ~4.85 bits), against mlx-lm's 4.5-bit file.
  That MLX file is also the weaker model: PPL 130.2 against 72.4 for Q4_K_M and 63.3 for MLX 8-bit.

### At the threshold (1 cell)

Gemma 4 E4B 4-bit pp4K: 2,756 (Q4_K_M) against mlx-lm's 2,907 on its 4-bit file, 0.948x. Different files and prompt GEMM types
(q4_k / q6_k against MLX 4-bit); at 512 and 16K Sharplight is ahead (1.26x, 1.03x). No cause filed. It needs the same-file run that
#2280 makes possible.

## #2236.2 Other findings

- **8-bit MLX files decode to BF16 in Sharplight** (#2279). On the same file decode is 0.57-0.74x of mlx-lm (Qwen3-1.7B / 4B) and
  the weights take twice the memory, so Qwen3-8B-8bit and gemma-4-e4b-it-8bit are not loaded on 16 GB (`n/a` rows). These are not
  best-engine gaps: Sharplight's Q8_0 GGUF is at or above mlx-lm's 8-bit file in 11 of the 12 decode cells (75.7 vs 73.2, 33.2 vs
  30.8, 17.8 vs 17.4, 27.1 vs 26.9 tok/s at depth 0) and at 0.98x in the other (Qwen3-1.7B at 16K).
- **mlx-community's Gemma 4 checkpoints do not load** (#2280): "2076 tensor(s) have no canonical mapping" (the audio and vision
  towers' `X.linear.weight` with `input_min/max`, `output_min/max`). Gemma 4 E4B therefore has no same-file cell against mlx-lm;
  the charts pair mlx-lm's MLX file with Sharplight's GGUF of the same bit width.
- **Memory on 16 GB** (#2283): with a Q8_0 GGUF, Sharplight keeps ~8 GB in the compressor for the whole run next to the weights
  in Metal buffers (Qwen3-8B: pressure level 4 and 2.2 M pages swapped out in the 16K run). llama.cpp stays near 1 GB of compressor and
  swaps only at tg16K. mlx-lm swaps most on Qwen3-8B-8bit (13.2 GB wired, 5.9 M pages). Runs that swapped are listed in the Memory
  table. Both causes above also show on Qwen3-1.7B 4-bit, where no engine swapped.
  Since #2283 (docs/macos.md "Resident before the upload (#2283)") this is gone: the 8 GB were the weights themselves, compressed while
  they were uploaded into buffers that were not yet wired, not a second copy; the Qwen3-8B Q8_0 runs up to 4,096 tokens now stay at
  pressure level 1 with a 1.7 GB compressor peak and no swap-outs.
- **PplBench at 2,048 logits rows overflows on Gemma's 262,144-token vocabulary** (#2282). The Gemma perplexities of Sharplight
  come from 1,024-row steps (fixed by #2282: 2,048-row steps give the same NLL).
- A single pass can be off by 10-15 % on this shared machine (Qwen3-1.7B Q8_0 tg16K: 36.3 and 31.7 tok/s in the two passes),
  which is why every cell is the faster pass.
