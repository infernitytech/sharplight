# s376 (#376): SiLU from e^-|x| (benchmarks §193.1)

Host: AMD Ryzen 9 7950X (Zen 4, AVX-512 VNNI: 4x32 int tile; `avx2` = AVX-VNNI 4x16), shared swarm machine (load 15-24).
Base = main ee6be193 (`x / (1 + VectorExp.Exp(-x))`), new = this branch (`UnaryVectorLoops.SiluV`: e = `ExpNonPositive(-|x|)`,
`select(x >= 0, x, x e) / (1 + e)`; `SiluRows` with call-free vector loops and the tails in a second pass).

## Micro benches (single thread, `taskset -c 14`), `micro.txt`

    SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_ISA=<isa> dotnet run --project tests/Sharplight.Cpu.Tests -c Release --no-build -- \
      -method "*SiluTileThroughput*" -method "*UnaryKernelThroughput*"

`Silu` = `UnaryKernelThroughput(Silu)`, µs per 8192 contiguous values; `4xN` = `SiluTileThroughput(N)`, ns per value of
`SiluRows` on 4-row tiles of N columns at row stride 3072 (the GEMM epilogue's shape). "old-exp+new-structure" is the new loop
structure with the old formula (measured once, not committed): the structure alone changes nothing.

The first form of this change kept `SiluTail` calls inside `SiluRows`' row loop; with the new formula's 13 broadcast constants the
JIT then spilled them around the call and reloaded all of them on every vector (`DOTNET_JitDisasm=SiluRows`), 1.4x slower per
value than base on tiles (`ab-spill-*.tsv` are model A/Bs of that form).

## Model A/B, `ab.sh` → `ab.tsv`

    bench/results/s376/ab.sh <base Sharplight.Cli.dll> <new Sharplight.Cli.dll> Qwen3-0.6B-Q8_0.gguf 5 20-23

4 threads pinned, prefill table (T>1) of `SHARPLIGHT_CPU_PROFILE=1 ... --cpu --bench 512`, columns: rep, path, build, gate ms
(`MatMul.Q8_0 3072x1024+Silu`), up ms (`MatMul.Q8_0 3072x1024`), gate - up, gate / up, prefill tok/s (median of 5).
Base and new alternate; the host's load moves whole runs by up to 2x, so compare gate - up within a run.
