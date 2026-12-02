
## qwen3-8b-fp8

| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |
|---|---:|---|---:|---:|---:|---:|---|
| Sharplight f16 KV | 16 | 1891 / 1901 / 1947 | 1901 | 45 | 7.8 | 22.1 | FAIL |
| Sharplight f16 KV | 64 | 5039 / 4871 / 4785 | 4871 | 227 | 11.0 | 61.8 | FAIL |
| Sharplight f16 KV | 128 | 5775 / 5837 / 5810 | 5810 | 514 | 17.8 | 68.5 | FAIL |
| Sharplight f8e4m3_b32 KV | 16 | 1893 / 1934 / 1910 | 1910 | 51 | 7.8 | 21.7 | FAIL |
| Sharplight f8e4m3_b32 KV | 64 | 5155 / 5145 / 5093 | 5145 | 157 | 10.8 | 62.9 | FAIL |
| Sharplight f8e4m3_b32 KV | 128 | 6061 / 6113 / 5999 | 6061 | 526 | 16.8 | 68.6 | FAIL |
| vLLM fp8 KV | 16 | 2000 / 1996 / 2007 | 2000 | 128 | 7.1 | 11.3 | ok |
| vLLM fp8 KV | 64 | 4967 / 4936 / 5011 | 4967 | 395 | 9.8 | 78.7 | ok |
| vLLM fp8 KV | 128 | 5911 / 5986 / 5949 | 5949 | 731 | 15.5 | 81.3 | ok |
| vLLM bf16 KV | 16 | 1861 / 1833 / 1862 | 1861 | 125 | 7.7 | 19.3 | ok |
| vLLM bf16 KV | 64 | 4425 / 4459 / 4581 | 4459 | 392 | 11.1 | 81.1 | ok |
| vLLM bf16 KV | 128 | 5426 / 5347 / 5412 | 5412 | 716 | 17.7 | 87.9 | ok |

ratios (median tok/s):
  16: f8/f16 1.005, f16/vLLM-fp8 0.950, f8/vLLM-fp8 0.955, f16/vLLM-bf16 1.021, vLLM fp8/bf16 1.074
  64: f8/f16 1.056, f16/vLLM-fp8 0.981, f8/vLLM-fp8 1.036, f16/vLLM-bf16 1.092, vLLM fp8/bf16 1.114
  128: f8/f16 1.043, f16/vLLM-fp8 0.977, f8/vLLM-fp8 1.019, f16/vLLM-bf16 1.073, vLLM fp8/bf16 1.099

## q8nvfp4

| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |
|---|---:|---|---:|---:|---:|---:|---|
| Sharplight f16 KV | 16 | 725 / 821 / 827 | 821 | 112 | 17.9 | 83.7 | FAIL |
| Sharplight f16 KV | 64 | 2012 / 1982 / 2067 | 2012 | 586 | 27.0 | 101.4 | FAIL |
| Sharplight f16 KV | 128 | 2074 / 2672 / 4558 | 2672 | 1319 | 36.7 | 203.6 | FAIL |
| Sharplight f8e4m3_b32 KV | 16 | 2427 / 2516 / 2540 | 2516 | 55 | 5.8 | 22.8 | FAIL |
| Sharplight f8e4m3_b32 KV | 64 | 6437 / 6348 / 6269 | 6348 | 245 | 8.1 | 54.2 | FAIL |
| Sharplight f8e4m3_b32 KV | 128 | 5298 / 7272 / 7194 | 7194 | 513 | 13.5 | 61.7 | FAIL |
| vLLM fp8 KV | 16 | 2082 / 1996 / 2052 | 2052 | 173 | 6.6 | 19.8 | ok |
| vLLM fp8 KV | 64 | 5984 / 5440 / 5330 | 5440 | 425 | 8.4 | 54.0 | ok |
| vLLM fp8 KV | 128 | 7334 / 7589 / 7535 | 7535 | 696 | 11.5 | 64.1 | ok |
| vLLM bf16 KV | 16 | 2044 / 2052 / 2057 | 2052 | 129 | 6.8 | 13.3 | ok |
| vLLM bf16 KV | 64 | 5902 / 5734 / 5637 | 5734 | 295 | 8.7 | 47.7 | ok |
| vLLM bf16 KV | 128 | 7952 / 7785 / 7592 | 7785 | 538 | 12.3 | 56.6 | ok |

ratios (median tok/s):
  16: f8/f16 3.065, f16/vLLM-fp8 0.400, f8/vLLM-fp8 1.227, f16/vLLM-bf16 0.400, vLLM fp8/bf16 1.000
  64: f8/f16 3.155, f16/vLLM-fp8 0.370, f8/vLLM-fp8 1.167, f16/vLLM-bf16 0.351, vLLM fp8/bf16 0.949
  128: f8/f16 2.693, f16/vLLM-fp8 0.355, f8/vLLM-fp8 0.955, f16/vLLM-bf16 0.343, vLLM fp8/bf16 0.968
