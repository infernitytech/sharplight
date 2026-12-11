Band ±5%, Sharplight CUDA against vLLM of the same hour. The 45 cells the reference left lost or level: **13 won / 10 level / 22 lost**. All 69 re-run cells: **36 / 11 / 22**.

| model | won | level | lost |
| --- | ---: | ---: | ---: |
| qwen4 | 36 | 11 | 22 |

| checkpoint | traffic | streams | metric | reference | Sharplight | vLLM | ratio | class |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **qwen4-fp8** | closed | 1 | tok/s | 1.02x (level) | 182 | 176 | 1.04x | level |
| **qwen4-fp8** | closed | 1 | TTFT p50 | 1.58x (lost) | 59.8 | 50.4 | 1.19x | **lost** |
| qwen4-fp8 | closed | 1 | ITL p99 | 0.94x (won) | 5.42 | 5.88 | 0.92x | won |
| **qwen4-fp8** | closed | 4 | tok/s | 0.88x (lost) | 444 | 494 | 0.90x | **lost** |
| **qwen4-fp8** | closed | 4 | TTFT p50 | 1.13x (lost) | 140 | 171 | 0.82x | won |
| **qwen4-fp8** | closed | 4 | ITL p99 | 1.04x (level) | 8.66 | 8.32 | 1.04x | level |
| **qwen4-fp8** | closed | 16 | tok/s | 0.80x (lost) | 1,087 | 1,275 | 0.85x | **lost** |
| **qwen4-fp8** | closed | 16 | TTFT p50 | 1.11x (lost) | 476 | 529 | 0.90x | won |
| **qwen4-fp8** | closed | 16 | ITL p99 | 1.11x (lost) | 12.0 | 11.4 | 1.06x | **lost** |
| **qwen4-fp8** | closed | 64 | tok/s | 0.74x (lost) | 1,881 | 2,304 | 0.82x | **lost** |
| **qwen4-fp8** | closed | 64 | TTFT p50 | 1.26x (lost) | 358 | 989 | 0.36x | won |
| qwen4-fp8 | closed | 64 | ITL p99 | 0.45x (won) | 120 | 328 | 0.37x | won |
| qwen4-fp8 | poisson | 1 | TTFT p50 | 0.94x (won) | 1,302 | 1,416 | 0.92x | won |
| qwen4-fp8 | poisson | 1 | ITL p99 | 0.95x (won) | 5.44 | 5.95 | 0.91x | won |
| **qwen4-fp8** | poisson | 4 | TTFT p50 | 1.22x (lost) | 64.2 | 67.8 | 0.95x | won |
| qwen4-fp8 | poisson | 4 | ITL p99 | 0.49x (won) | 9.68 | 19.7 | 0.49x | won |
| **qwen4-fp8** | poisson | 16 | TTFT p50 | 1.39x (lost) | 89.7 | 77.2 | 1.16x | **lost** |
| **qwen4-fp8** | poisson | 16 | ITL p99 | 1.17x (lost) | 55.8 | 44.7 | 1.25x | **lost** |
| **qwen4-fp8** | poisson | 64 | TTFT p50 | 1.05x (lost) | 76.9 | 88.6 | 0.87x | won |
| **qwen4-fp8** | poisson | 64 | ITL p99 | 1.41x (lost) | 69.5 | 60.2 | 1.16x | **lost** |
| **qwen4-fp8** | long | 16 | tok/s | 0.69x (lost) | 318 | 470 | 0.68x | **lost** |
| qwen4-fp8 | long | 16 | TTFT p50 | 0.52x (won) | 827 | 1,593 | 0.52x | won |
| qwen4-fp8 | long | 16 | ITL p99 | 0.61x (won) | 251 | 398 | 0.63x | won |
| qwen4-nvfp4 | closed | 1 | tok/s | 1.19x (won) | 194 | 160 | 1.21x | won |
| **qwen4-nvfp4** | closed | 1 | TTFT p50 | 1.52x (lost) | 55.9 | 49.4 | 1.13x | **lost** |
| qwen4-nvfp4 | closed | 1 | ITL p99 | 0.82x (won) | 5.09 | 6.59 | 0.77x | won |
| **qwen4-nvfp4** | closed | 4 | tok/s | 0.96x (level) | 505 | 516 | 0.98x | level |
| **qwen4-nvfp4** | closed | 4 | TTFT p50 | 1.20x (lost) | 142 | 149 | 0.96x | level |
| qwen4-nvfp4 | closed | 4 | ITL p99 | 0.94x (won) | 7.53 | 7.77 | 0.97x | level |
| **qwen4-nvfp4** | closed | 16 | tok/s | 0.86x (lost) | 1,283 | 1,401 | 0.92x | **lost** |
| **qwen4-nvfp4** | closed | 16 | TTFT p50 | 1.15x (lost) | 432 | 479 | 0.90x | won |
| **qwen4-nvfp4** | closed | 16 | ITL p99 | 0.98x (level) | 10.2 | 10.5 | 0.98x | level |
| **qwen4-nvfp4** | closed | 64 | tok/s | 0.78x (lost) | 2,249 | 2,561 | 0.88x | **lost** |
| **qwen4-nvfp4** | closed | 64 | TTFT p50 | 2.31x (lost) | 318 | 880 | 0.36x | won |
| qwen4-nvfp4 | closed | 64 | ITL p99 | 0.07x (won) | 106 | 292 | 0.36x | won |
| qwen4-nvfp4 | poisson | 1 | TTFT p50 | 0.85x (won) | 1,225 | 1,470 | 0.83x | won |
| qwen4-nvfp4 | poisson | 1 | ITL p99 | 0.82x (won) | 5.12 | 6.49 | 0.79x | won |
| **qwen4-nvfp4** | poisson | 4 | TTFT p50 | 1.24x (lost) | 60.4 | 60.8 | 0.99x | level |
| qwen4-nvfp4 | poisson | 4 | ITL p99 | 0.90x (won) | 8.35 | 12.3 | 0.68x | won |
| **qwen4-nvfp4** | poisson | 16 | TTFT p50 | 1.47x (lost) | 78.2 | 70.7 | 1.11x | **lost** |
| **qwen4-nvfp4** | poisson | 16 | ITL p99 | 1.17x (lost) | 50.0 | 44.2 | 1.13x | **lost** |
| **qwen4-nvfp4** | poisson | 64 | TTFT p50 | 1.10x (lost) | 70.6 | 86.5 | 0.82x | won |
| **qwen4-nvfp4** | poisson | 64 | ITL p99 | 1.44x (lost) | 62.4 | 65.9 | 0.95x | won |
| **qwen4-nvfp4** | long | 16 | tok/s | 0.69x (lost) | 352 | 515 | 0.68x | **lost** |
| qwen4-nvfp4 | long | 16 | TTFT p50 | 0.53x (won) | 760 | 1,445 | 0.53x | won |
| qwen4-nvfp4 | long | 16 | ITL p99 | 0.62x (won) | 230 | 360 | 0.64x | won |
| qwen4-w4a16 | closed | 1 | tok/s | 1.11x (won) | 203 | 180 | 1.13x | won |
| **qwen4-w4a16** | closed | 1 | TTFT p50 | 1.46x (lost) | 58.0 | 52.1 | 1.11x | **lost** |
| qwen4-w4a16 | closed | 1 | ITL p99 | 0.87x (won) | 4.86 | 5.72 | 0.85x | won |
| **qwen4-w4a16** | closed | 4 | tok/s | 0.96x (level) | 536 | 547 | 0.98x | level |
| **qwen4-w4a16** | closed | 4 | TTFT p50 | 1.06x (lost) | 152 | 173 | 0.88x | won |
| **qwen4-w4a16** | closed | 4 | ITL p99 | 0.97x (level) | 7.02 | 7.22 | 0.97x | level |
| **qwen4-w4a16** | closed | 16 | tok/s | 0.74x (lost) | 1,117 | 1,425 | 0.78x | **lost** |
| **qwen4-w4a16** | closed | 16 | TTFT p50 | 0.99x (level) | 475 | 565 | 0.84x | won |
| **qwen4-w4a16** | closed | 16 | ITL p99 | 1.23x (lost) | 11.8 | 9.71 | 1.22x | **lost** |
| **qwen4-w4a16** | closed | 64 | tok/s | 0.76x (lost) | 2,000 | 2,374 | 0.84x | **lost** |
| **qwen4-w4a16** | closed | 64 | TTFT p50 | 2.13x (lost) | 343 | 1,059 | 0.32x | won |
| qwen4-w4a16 | closed | 64 | ITL p99 | 0.43x (won) | 117 | 351 | 0.33x | won |
| qwen4-w4a16 | poisson | 1 | TTFT p50 | 0.86x (won) | 1,141 | 1,354 | 0.84x | won |
| qwen4-w4a16 | poisson | 1 | ITL p99 | 0.86x (won) | 4.87 | 5.81 | 0.84x | won |
| **qwen4-w4a16** | poisson | 4 | TTFT p50 | 1.21x (lost) | 64.3 | 67.4 | 0.96x | level |
| qwen4-w4a16 | poisson | 4 | ITL p99 | 0.38x (won) | 7.67 | 19.8 | 0.39x | won |
| **qwen4-w4a16** | poisson | 16 | TTFT p50 | 1.37x (lost) | 86.9 | 74.8 | 1.16x | **lost** |
| **qwen4-w4a16** | poisson | 16 | ITL p99 | 1.06x (lost) | 45.7 | 45.5 | 1.01x | level |
| **qwen4-w4a16** | poisson | 64 | TTFT p50 | 1.08x (lost) | 75.6 | 86.8 | 0.87x | won |
| **qwen4-w4a16** | poisson | 64 | ITL p99 | 1.38x (lost) | 66.2 | 57.6 | 1.15x | **lost** |
| **qwen4-w4a16** | long | 16 | tok/s | 0.69x (lost) | 322 | 465 | 0.69x | **lost** |
| qwen4-w4a16 | long | 16 | TTFT p50 | 0.48x (won) | 814 | 1,690 | 0.48x | won |
| qwen4-w4a16 | long | 16 | ITL p99 | 0.56x (won) | 243 | 422 | 0.58x | won |

Bold checkpoint: a cell the reference left lost or level against vLLM (the gate); the others are neighbours. Bold class: lost.
