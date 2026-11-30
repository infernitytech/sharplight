# s193 (#368): SiLU epilogue of the CPU GEMMs

Host: AMD EPYC 7663 (Zen 3, AVX2, no VNNI: 4x8 `pmaddubsw` int tile), shared swarm machine, 4 threads pinned
(`SHARPLIGHT_CPU_THREADS=4 taskset -c 0-3`). Model `Qwen3-0.6B-Q8_0.gguf`, prefill table (T>1) of

    SHARPLIGHT_CPU_PROFILE=1 dotnet samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll Qwen3-0.6B-Q8_0.gguf --cpu --bench 512

196 calls each (28 layers x 7 passes), 512 x 3072 outputs per call. Gate = `MatMul.Q8_0 3072x1024+Silu`, up = `MatMul.Q8_0 3072x1024`.

| build | path | gate ms | up ms | gate - up | gate / up |
|---|---|---:|---:|---:|---:|
| main a622afd0 | int GEMM avx2 | 1799.8 | 1630.9 | +168.9 | 1.104 |
| main a622afd0 | int GEMM avx2 | 1808.7 | 1619.8 | +188.9 | 1.117 |
| main a622afd0 | int GEMM avx2 | 1841.8 | 1646.8 | +195.0 | 1.118 |
| main a622afd0 | v128 + emulated sdot (`SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1`) | 3620.4 | 3240.7 | +379.7 | 1.117 |
| main a622afd0 | f32 GEMM (`SHARPLIGHT_CPU_INT_GEMM=0`) | 2118.1 | 2001.2 | +116.9 | 1.058 |
| #368 per-tile `ApplyTile` | int GEMM avx2 | 1730.5 | 1635.7 | +94.8 | 1.058 |
| #368 per-tile `ApplyTile` | int GEMM avx2 | 1749.9 | 1625.0 | +124.9 | 1.077 |
| #368 per-tile `ApplyTile` | v128 + emulated sdot | 3543.9 | 3243.2 | +300.7 | 1.093 |
| #368 per-tile `ApplyTile` | f32 GEMM | 1978.3 | 1886.0 | +92.3 | 1.049 |
| variant: one `ApplyTile` per task block (dropped) | int GEMM avx2 | 1860.1 | 1744.8 | +115.3 | 1.066 |
| variant: one `ApplyTile` per task block (dropped) | int GEMM avx2 | 1898.8 | 1790.6 | +108.2 | 1.060 |

Note: under `v128` on x86 neither `Use256` nor `UseNeon` is set, so SiLU runs the scalar `MathF.Exp` loop there; the emulated
column shows the dispatch saving, not the Arm64 NEON arithmetic.
