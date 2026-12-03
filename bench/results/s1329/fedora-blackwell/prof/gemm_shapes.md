# 2,048-row prompt step (one 2,048-token prompt from an empty cache), per-call GPU time of the large GEMMs (µs)
# Sharplight: sl_prompt2048.txt (BatchBench --profile, serialized launches, 10 steps). vLLM 0.33.0: the torch trace of
# vllm_prompt2048.txt (s54_vllm_decode_profile.py --prefill 2048 --seqs 1 --batch 2048), CUTLASS kernels grouped by grid.
| GEMM | calls / step | Sharplight | vLLM | SL / vLLM |
|---|---:|---:|---:|---:|
| FP8 linear-attn in-proj [5120 → 10240+6144] | 48 | 802 | 686 | 1.17 |
| FP8 attention q/k/v [5120 → 12288+1024+1024] | 16 | 716 | 614 | 1.17 |
| FP8 out / o-proj [6144 → 5120] (64) + FP8 MLP down [17408 → 5120] (8) | 72 | 302 / 845 (362 mean) | 334 mean | 1.08 |
| FP8 MLP gate/up [5120 → 17408]x2, layers 56-63 (vLLM: + SiLU·mul·quant 103) | 8 | 1,767 | 1,592 + 103 | 1.04 |
| NVFP4 MLP gate/up [5120 → 17408]x2 (SL: SiLU·mul + FP4 out fused; vLLM: + triton SiLU·mul·FP4 quant 96) | 56 | 946 | 702 + 96 | 1.19 |
| NVFP4 MLP down [17408 → 5120] (vLLM: + cvt_fp16_to_fp4 14) | 56 | 467 | 377 + 14 | 1.19 |
| all FP8 GEMMs, ms per step | | 90.7 | 79.5 (+0.8 quant) | 1.13 |
| all FP4 GEMMs + their quantization, ms per step | | 79.8 | 67.4 | 1.18 |
| step (profile sum / annotated range), ms | | 214.7 | 186.9 | 1.15 |
