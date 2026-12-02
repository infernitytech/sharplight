# C API samples

Hosts of Sharplight's C API ([docs/c-api.md](../../docs/c-api.md)) built against a C API package: a release asset
`sharplight-c-<version>-<rid>` (`include/`, `lib/`), the `Sharplight.Native` NuGet package (`runtimes/<rid>/native/`,
`build/native/include/`), or a local build (`dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out`, then
`packaging/c-api/package.sh linux-x64 out 0.0.0-local dist`; on Linux see docs/c-api.md "Build and files" for the sysroot or
`GLIBC_MAX`).

`PKG` below is the package folder. Any small GGUF chat model works, e.g. SmolLM2-135M-Instruct Q8_0 (145 MB, what CI uses).
`SHARPLIGHT_SAMPLE_STORAGE` is the engine's storage root (compiled kernels); required on Windows, `/tmp/...` elsewhere by default.

## C (`c/chat.c`)

One question, one answer:

```sh
cc -std=c11 c/chat.c -I"$PKG/include" -L"$PKG/lib" -lSharplight.Native -Wl,-rpath,"$PKG/lib" -o chat   # Linux, macOS
./chat model.gguf [cpu|gpu|vulkan|metal]
clang -std=c11 c/chat.c -I"$PKG/include" "$PKG/lib/Sharplight.Native.lib" -o chat.exe                   # Windows; DLLs on PATH or next to chat.exe
```

The full test of every function is `tools/c-api-check/smoke.c`.

## Rust (`rust/`)

Hand-written bindings (`src/sys.rs`, no crates), a JSON-schema answer, a streamed answer cancelled from its text callback, callbacks
that never unwind into the library (`catch_unwind`):

```sh
cd rust
SHARPLIGHT_LIB_DIR="$PKG/lib" cargo run --release -- model.gguf [device]
```

`build.rs` links `Sharplight.Native` from `SHARPLIGHT_LIB_DIR` and sets the rpath on Linux and macOS; on Windows put `$PKG/lib` on
`PATH`. On macOS, sign the program and every library in `lib/` before shipping (docs/c-api.md "Distribution").
