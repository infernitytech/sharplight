
## qwen3-8b-fp8

| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |
|---|---:|---|---:|---:|---:|---:|---|
| Sharplight f16 KV | 16 | 1912 / 1944 / 1950 | 1944 | 47 | 7.7 | 22.5 | FAIL |
| Sharplight f16 KV | 64 | 4963 / 4815 / 4862 | 4862 | 178 | 11.3 | 50.4 | FAIL |
| Sharplight f16 KV | 128 | 5800 / 5803 / 5742 | 5800 | 505 | 18.0 | 68.4 | FAIL |
| Sharplight f8e4m3_b32 KV | 16 | 1888 / 1925 / 1921 | 1921 | 49 | 7.8 | 23.2 | FAIL |
| Sharplight f8e4m3_b32 KV | 64 | 5078 / 5084 / 5023 | 5078 | 189 | 10.8 | 65.5 | FAIL |
| Sharplight f8e4m3_b32 KV | 128 | 5998 / 6037 / 5982 | 5998 | 515 | 17.0 | 70.6 | FAIL |
| vLLM fp8 KV | 16 | 1988 / 1992 / 1989 | 1989 | 128 | 7.1 | 11.8 | ok |
| vLLM fp8 KV | 64 | 4941 / 4968 / 4949 | 4949 | 395 | 9.8 | 79.5 | ok |
| vLLM fp8 KV | 128 | 5865 / 5923 / 5910 | 5910 | 734 | 15.6 | 81.4 | ok |

ratios (median tok/s):
  16: f8/f16 0.988, f16/vLLM-fp8 0.977, f8/vLLM-fp8 0.966, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  64: f8/f16 1.044, f16/vLLM-fp8 0.983, f8/vLLM-fp8 1.026, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  128: f8/f16 1.034, f16/vLLM-fp8 0.981, f8/vLLM-fp8 1.015, f16/vLLM-bf16 -, vLLM fp8/bf16 -

## q8nvfp4

| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |
|---|---:|---|---:|---:|---:|---:|---|
| Sharplight f16 KV | 16 | 2613 / 2700 / 2677 | 2677 | 46 | 5.5 | 20.3 | FAIL |
| Sharplight f16 KV | 64 | 6050 / 6137 / 6100 | 6100 | 234 | 8.6 | 53.3 | FAIL |
| Sharplight f16 KV | 128 | 7320 / 7413 / 7424 | 7413 | 450 | 13.3 | 56.7 | FAIL |
| Sharplight f8e4m3_b32 KV | 16 | 2606 / 2705 / 2666 | 2666 | 48 | 5.5 | 20.6 | FAIL |
| Sharplight f8e4m3_b32 KV | 64 | 6159 / 6235 / 6246 | 6235 | 273 | 8.1 | 54.0 | FAIL |
| Sharplight f8e4m3_b32 KV | 128 | 7741 / 7712 / 7841 | 7741 | 481 | 12.3 | 58.6 | FAIL |
| vLLM fp8 KV | 16 | 1940 / 2129 / 1955 | 1955 | 154 | 7.0 | 48.2 | ok |
| vLLM fp8 KV | 64 | 6190 / 5564 / 5971 | 5971 | 367 | 7.8 | 47.0 | ok |
| vLLM fp8 KV | 128 | 7593 / 8634 / 8661 | 8634 | 587 | 10.5 | 50.1 | ok |

ratios (median tok/s):
  16: f8/f16 0.996, f16/vLLM-fp8 1.369, f8/vLLM-fp8 1.364, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  64: f8/f16 1.022, f16/vLLM-fp8 1.022, f8/vLLM-fp8 1.044, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  128: f8/f16 1.044, f16/vLLM-fp8 0.859, f8/vLLM-fp8 0.897, f16/vLLM-bf16 -, vLLM fp8/bf16 -
