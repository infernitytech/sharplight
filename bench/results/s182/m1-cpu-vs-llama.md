### Sharplight CPU vs llama.cpp CPU (macOS arm64, Apple M1 (virtual), 3 vCPU)

**macOS arm64, Apple M1 (virtual), 3 vCPU**, 3 threads; tok/s, mean ± sd of the runs; llama.cpp CPU 1ab7e5a (`llama-bench -p 128,512 -n 128 -r 3 -ngl 0`, no BLAS / Metal), Sharplight `--cpu --bench 128` / `--bench 512` (5 prefills; decode: one run of 64 steps after the prompt). Ratio = Sharplight / llama.cpp.

| Model | Test | llama.cpp | Sharplight | Ratio |
| --- | --- | --- | --- | --- |
| smoke | pp128 | 174.3 ± 27.2 | 421.7 ± 108.2 | 2.42x |
| smoke | pp512 | 164.2 ± 19.7 | 566.8 ± 9.3 | 3.45x |
| smoke | tg128 (Sharplight: 64 steps after 128) | 86.3 ± 2.6 | 67.7 ± 0.0 | 0.78x |
| qwen3-0.6b-q8_0 | pp128 | 596.7 ± 17.9 | 332.4 ± 24.7 | 0.56x |
| qwen3-0.6b-q8_0 | pp512 | 414.0 ± 51.6 | 329.5 ± 19.2 | 0.80x |
| qwen3-0.6b-q8_0 | tg128 (Sharplight: 64 steps after 128) | 54.9 ± 12.1 | 43.4 ± 0.0 | 0.79x |

`SHARPLIGHT_CPU_PROFILE=1 --cpu --bench 512` on smoke.gguf (top 12 ops; T=1 decode, T>1 prefill):

```
cpu profile T=1: 1374.6 ms total
  MatMul.Q5_0 4864x896+Silu                     297.3 ms  21.6%     1560 calls
  MatMul.Q5_0 4864x896                          282.1 ms  20.5%     1560 calls
  MatMul.Q8_0 151936x896                        207.0 ms  15.1%       65 calls
  CachedAttention.tiled                         194.1 ms  14.1%     1560 calls
  MatMul.Q6_K 896x4864+Add                      125.6 ms   9.1%      780 calls
  MatMul.Q4_K 896x4864+Add                       98.0 ms   7.1%      780 calls
  MatMul.Q5_0 896x896+Bias                       72.7 ms   5.3%     1560 calls
  MatMul.Q5_0 896x896+Add                        60.3 ms   4.4%     1560 calls
  MatMul.Q5_0 128x896+Bias                       18.5 ms   1.3%     2340 calls
  Binary.Mul                                      5.1 ms   0.4%     1560 calls
  Rope                                            4.4 ms   0.3%     3120 calls
  MatMul.Q8_0 128x896+Bias                        4.3 ms   0.3%      780 calls
cpu profile T>1: 7416.2 ms total
  MatMul.Q5_0 4864x896+Silu                    2135.6 ms  28.8%      168 calls
  MatMul.Q5_0 4864x896                         1517.2 ms  20.5%      168 calls
  MatMul.Q6_K 896x4864+Add                     1101.1 ms  14.8%       84 calls
  MatMul.Q4_K 896x4864+Add                      829.4 ms  11.2%       84 calls
  CachedAttention.tiled                         624.2 ms   8.4%      168 calls
  MatMul.Q5_0 896x896+Add                       368.4 ms   5.0%      168 calls
  MatMul.Q5_0 896x896+Bias                      349.9 ms   4.7%      168 calls
  Binary.Mul                                    144.6 ms   2.0%      168 calls
  MatMul.Q5_0 128x896+Bias                      103.3 ms   1.4%      252 calls
  Rope                                           78.2 ms   1.1%      336 calls
  MatMul.Q8_0 151936x896                         57.8 ms   0.8%        7 calls
  Row.RmsNorm                                    44.1 ms   0.6%      343 calls
```

##[notice]**macOS arm64, Apple M1 (virtual), 3 vCPU**, 3 threads; tok/s, mean ± sd of the runs; llama.cpp CPU 1ab7e5a (`llama-bench -p 128,512 -n 128 -r 3 -ngl 0`, no BLAS / Metal), Sharplight `--cpu --bench 128` / `--bench 512` (5 prefills; decode: one run of 64 steps after the prompt). Ratio = Sharplight / llama.cpp.
