# sharplight_cpu

Native CPU kernels of Sharplight.Cpu that .NET cannot express: the SME int8 GEMM of Apple M4 and later (#1803, `src/sme_int8.c`,
osx-arm64) and the AMX int8 / bf16 GEMMs of Intel Xeon 4th gen and later (#2036, `src/amx.c`, linux-x64). API and packed layouts in
`include/sharplight_cpu.h`. `build.sh [osx-arm64|linux-x64] [--test]` builds the host's `out/<rid>/libsharplight_cpu.{dylib,so}` (and runs
the C test, which skips without the unit; `SLCPU_TEST_RUNNER="sde64 -spr --"` runs the AMX test under Intel SDE; the managed tests use the scalar reference kernel instead, .NET does not run under SDE). Sharplight.Cpu builds it
on macOS / Linux x64 hosts by itself and runs its managed kernels when it is missing.
Notes: docs/notes/cpu-kernels.md "Native SME int8 kernel" and "Native AMX kernels".
