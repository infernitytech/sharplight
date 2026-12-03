BenchTests.MatMulPrefill, CUDA, RTX 5090, SHARPLIGHT_BENCH_TYPES=f8e4m3_b128 SHARPLIGHT_BENCH_COPIES=6 SHARPLIGHT_BENCH_ITERS=30
(per-launch minima summed / copies; with 6 copies sharing x, three of them form a q / k / v group, so "single" rows mix single and
multi-output launches — the same mix on both sides). "decode" = this branch (gemm_fp8_decode.cu, #1109 configuration), "native" =
SHARPLIGHT_FP8_DECODE_KERNEL=0 (gemm_fp8_native.cu 32-row token tiles). µs per product.

| rows | shape K->N | dual | decode | native |
|---:|---|---|---:|---:|
| 16 | 4096->12288 | dual | 71 | 85 |
| 16 | 5120->17408 | dual | 118 | 133 |
| 16 | 4096->12288 | single | 42 | 46 |
| 16 | 5120->17408 | single | 60 | 69 |
| 16 | 12288->4096 | single | 36 | 43 |
| 16 | 17408->5120 | single | 62 | 67 |
| 16 | 4096->4096 | single | 12 | 18 |
| 16 | 6144->5120 | single | 24 | 27 |
| 16 | 4096->6144 | single | 20 | 25 |
| 16 | 5120->16384 | single | 56 | 65 |
| 32 | 4096->12288 | dual | 71 | 79 |
| 32 | 5120->17408 | dual | 121 | 122 |
| 32 | 4096->12288 | single | 55 | 44 |
| 32 | 5120->17408 | single | 68 | 63 |
| 32 | 12288->4096 | single | 39 | 41 |
| 32 | 17408->5120 | single | 63 | 65 |
| 32 | 4096->4096 | single | 18 | 13 |
| 32 | 6144->5120 | single | 28 | 26 |
| 32 | 4096->6144 | single | 25 | 20 |
| 32 | 5120->16384 | single | 61 | 59 |

32 rows measured with SHARPLIGHT_FP8_DECODE_MAX_ROWS=32 semantics (four token fragments, two weight fragments, split 8).
