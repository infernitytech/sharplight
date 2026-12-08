# #2444: Metal kernel variants against the GPU's threadgroup start order (Mac mini M6)

Tools behind docs/benchmarks/2444.md.

| file | what |
| --- | --- |
| `ab.sh` | per-kernel Metal profiles (`SHARPLIGHT_MTL_PROFILE=1`) of several variants of one model, alternated per round in one call; a variant is a set of environment variables (kernel macros through `SHARPLIGHT_GEMM_SG_MACROS`), or another build's CLI (`VARIANT_CLI=<path>`) for source changes |
| `kernels.py` | GPU ms per launch class (label without the node name) of one or more profiles, side by side |

```bash
# form 2's group size on an 8-bit file, three rounds
bench/s2444/ab.sh ~/models/s2236/gguf/Qwen3-4B-Q8_0.gguf q8 2048 3 base@ "g2@SHARPLIGHT_GEMM_SG_MACROS=SG_TM2_G=2"
# form 1 with and without the start-order tile order
bench/s2444/ab.sh ~/models/s2236/Qwen3-8B-4bit q8b 2048 2 f1@SHARPLIGHT_GEMM_TM_FORM=1 "f1old@SHARPLIGHT_GEMM_TM_FORM=1 SHARPLIGHT_GEMM_SG_MACROS=SG_ORD=0"
# the start order on a grid with a depth, 256 threads per group
swiftc -O bench/s2435/tg_order.swift -o /tmp/tg_order && /tmp/tg_order 20 16 200000 4 256
```

Compare only columns of one call (same minutes); the first run of a call of long profiles (8K tokens and more) can be ~2 % faster
than the rest (GPU power state, docs/benchmarks/2435.md). Models: `bench/s1292/fetch.py <repo> <file|-> ~/models/s2236/...`.
