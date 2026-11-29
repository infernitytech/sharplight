### Sharplight CPU vs llama.cpp CPU (Linux arm64, Neoverse N2, 4 vCPU)

**Linux arm64, Neoverse N2, 4 vCPU**, 4 threads; tok/s, mean ± sd of the runs; llama.cpp CPU 1ab7e5a (`llama-bench -p 128,512 -n 128 -r 3 -ngl 0`, no BLAS / Metal), Sharplight `--cpu --bench 128` / `--bench 512` (5 prefills; decode: one run of 64 steps after the prompt). Ratio = Sharplight / llama.cpp.

| Model | Test | llama.cpp | Sharplight | Ratio |
| --- | --- | --- | --- | --- |
| smoke | pp128 | 145.2 ± 0.3 | 416.2 ± 12.2 | 2.87x |
| smoke | pp512 | 131.7 ± 0.3 | 435.7 ± 1.7 | 3.31x |
| smoke | tg128 (Sharplight: 64 steps after 128) | 74.7 ± 3.6 | 51.7 ± 0.0 | 0.69x |
| qwen3-0.6b-q8_0 | pp128 | 307.5 ± 4.5 | 363.2 ± 8.6 | 1.18x |
| qwen3-0.6b-q8_0 | pp512 | 167.4 ± 0.1 | 359.2 ± 1.6 | 2.15x |
| qwen3-0.6b-q8_0 | tg128 (Sharplight: 64 steps after 128) | 88.3 ± 0.9 | 51.6 ± 0.0 | 0.58x |

`SHARPLIGHT_CPU_PROFILE=1 --cpu --bench 512` on smoke.gguf (top 12 ops; T=1 decode, T>1 prefill):

```
cpu profile T=1: 1366.3 ms total
  MatMul.Q5_0 4864x896+Silu                     321.3 ms  23.5%     1560 calls
  MatMul.Q5_0 4864x896                          287.9 ms  21.1%     1560 calls
  MatMul.Q8_0 151936x896                        180.2 ms  13.2%       65 calls
  CachedAttention.tiled                         168.1 ms  12.3%     1560 calls
  MatMul.Q6_K 896x4864+Add                      140.2 ms  10.3%      780 calls
  MatMul.Q4_K 896x4864+Add                       96.5 ms   7.1%      780 calls
  MatMul.Q5_0 896x896+Bias                       65.2 ms   4.8%     1560 calls
  MatMul.Q5_0 896x896+Add                        61.8 ms   4.5%     1560 calls
  MatMul.Q5_0 128x896+Bias                       22.8 ms   1.7%     2340 calls
  Rope                                            7.0 ms   0.5%     3120 calls
  MatMul.Q8_0 128x896+Bias                        5.6 ms   0.4%      780 calls
  Binary.Mul                                      4.4 ms   0.3%     1560 calls
cpu profile T>1: 8355.5 ms total
  MatMul.Q5_0 4864x896+Silu                    2428.3 ms  29.1%      168 calls
  MatMul.Q5_0 4864x896                         1745.3 ms  20.9%      168 calls
  MatMul.Q6_K 896x4864+Add                     1353.1 ms  16.2%       84 calls
  MatMul.Q4_K 896x4864+Add                      978.2 ms  11.7%       84 calls
  CachedAttention.tiled                         730.8 ms   8.7%      168 calls
  MatMul.Q5_0 896x896+Bias                      374.9 ms   4.5%      168 calls
  MatMul.Q5_0 896x896+Add                       367.5 ms   4.4%      168 calls
  MatMul.Q5_0 128x896+Bias                      103.6 ms   1.2%      252 calls
  Rope                                           74.4 ms   0.9%      336 calls
  Binary.Mul                                     67.8 ms   0.8%      168 calls
  MatMul.Q8_0 128x896+Bias                       36.8 ms   0.4%       84 calls
  Row.RmsNorm                                    36.4 ms   0.4%      343 calls
```

##[notice]**Linux arm64, Neoverse N2, 4 vCPU**, 4 threads; tok/s, mean ± sd of the runs; llama.cpp CPU 1ab7e5a (`llama-bench -p 128,512 -n 128 -r 3 -ngl 0`, no BLAS / Metal), Sharplight `--cpu --bench 128` / `--bench 512` (5 prefills; decode: one run of 64 steps after the prompt). Ratio = Sharplight / llama.cpp.
