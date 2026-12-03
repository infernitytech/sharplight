
## qwen3-8b-fp8

| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |
|---|---:|---|---:|---:|---:|---:|---|
| Sharplight f16 KV | 16 | 1922 / 1943 / 1929 | 1929 | 49 | 7.8 | 22.2 | ok |
| Sharplight f16 KV | 64 | 4978 / 4961 / 4844 | 4961 | 197 | 11.0 | 62.9 | ok |
| Sharplight f16 KV | 128 | 5826 / 5849 / 5869 | 5849 | 518 | 17.9 | 68.1 | ok |
| Sharplight f8e4m3_b32 KV | 16 | 1864 / 1924 / 1915 | 1915 | 55 | 7.8 | 22.1 | ok |
| Sharplight f8e4m3_b32 KV | 64 | 5090 / 4952 / 5085 | 5085 | 242 | 10.6 | 64.6 | ok |
| Sharplight f8e4m3_b32 KV | 128 | 6053 / 6009 / 5979 | 6009 | 546 | 16.9 | 69.8 | ok |

ratios (median tok/s):
  16: f8/f16 0.992, f16/vLLM-fp8 -, f8/vLLM-fp8 -, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  64: f8/f16 1.025, f16/vLLM-fp8 -, f8/vLLM-fp8 -, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  128: f8/f16 1.027, f16/vLLM-fp8 -, f8/vLLM-fp8 -, f16/vLLM-bf16 -, vLLM fp8/bf16 -

## q8nvfp4

| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |
|---|---:|---|---:|---:|---:|---:|---|
| Sharplight f16 KV | 16 | 2613 / 2710 / 2735 | 2710 | 45 | 5.5 | 19.5 | ok |
| Sharplight f16 KV | 64 | 6237 / 6126 / 6082 | 6126 | 250 | 8.4 | 52.2 | ok |
| Sharplight f16 KV | 128 | 7341 / 7555 / 7576 | 7555 | 453 | 13.3 | 58.1 | ok |
| Sharplight f8e4m3_b32 KV | 16 | 2591 / 2704 / 2675 | 2675 | 48 | 5.5 | 20.5 | ok |
| Sharplight f8e4m3_b32 KV | 64 | 6202 / 6343 / 6284 | 6284 | 261 | 8.0 | 54.0 | ok |
| Sharplight f8e4m3_b32 KV | 128 | 7783 / 7924 / 7911 | 7911 | 487 | 12.2 | 57.5 | ok |

ratios (median tok/s):
  16: f8/f16 0.987, f16/vLLM-fp8 -, f8/vLLM-fp8 -, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  64: f8/f16 1.026, f16/vLLM-fp8 -, f8/vLLM-fp8 -, f16/vLLM-bf16 -, vLLM fp8/bf16 -
  128: f8/f16 1.047, f16/vLLM-fp8 -, f8/vLLM-fp8 -, f16/vLLM-bf16 -, vLLM fp8/bf16 -
