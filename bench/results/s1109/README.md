Raw output of docs/benchmarks.md section 342 (#1109), RTX 5090 (machine 9031898e6dc8), CUDA.
harness/  bench/s84_fp8dec sweeps (RF / KS / RT / NT; "back to back" = mean over weight copies totalling >= 1 GB, grid = all tiles)
matmul/   BenchTests.MatMulPrefill per shape
steps/    BatchBench --profile 16 of Qwen3-8B-FP8 (main_* = origin/main 44668c02, br_* = this branch before merging 0f2dce5e1)
serve/    bench/s234_gate.sh serve, 16 streams, 2 rounds: branch/ (warm kernel cache), main/ (0f2dce5e1), vllm/ (0.33), branch_cold/ (first run, 52 kernels compiled during it: discarded)
