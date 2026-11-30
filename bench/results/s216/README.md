# Benchmarks section 216 (#156): merged q / k / v split-K matvec in the row-invariant buckets

- `uncapped/`: unprofiled BatchBench steps with every bucket merged (new) against main 160e2322 (base); Vulkan 3 rounds, CUDA 2. Files named `cuda_*` are CUDA.
- `spec/`, `prof/`: SpecBench and profiled BatchBench with the default cap of 2 rows (`run.sh`).
- `ident/`: greedy CLI output k = 0 / 3 (`ident.sh`; stdout in .txt, log in .log); `ident_base/`: CUDA FP8 of main 5e5f56ff.
- `tests/`: test logs; `verif_cuda*` are of the first merged build and of its base dc9cf6fc, the others of the final build.
