# sharplight_cpu

Native CPU kernels of Sharplight.Cpu that .NET cannot express (#1803): the SME int8 GEMM of Apple M4 and later (`src/sme_int8.c`; API and
packed layouts in `include/sharplight_cpu.h`). osx-arm64 only; `build.sh [--test]` builds `out/osx-arm64/libsharplight_cpu.dylib` (and runs
the C test, which skips without SME). Sharplight.Cpu builds it on macOS hosts by itself and runs its managed kernels when it is missing.
Notes: docs/notes/cpu-kernels.md "Native SME int8 kernel".
