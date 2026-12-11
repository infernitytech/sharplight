# C API

`src/Sharplight.Native` publishes Sharplight as a NativeAOT shared library with a C header,
[`sharplight.h`](../src/Sharplight.Native/include/sharplight.h), for hosts written in Rust, C, C++ or anything that calls C. No .NET
runtime, JIT, HTTP server or ICU is needed on the target machine (the library is built with `InvariantGlobalization=true`;
tokenization and Unicode normalization give the same results as with ICU, docs/native-aot.md "Globalization (ICU)"). This document is the contract; the header has the functions.

| Part | Contents | State |
| --- | --- | --- |
| 1 (#649) | engine, devices, logging, errors, versions | done |
| 2 (#663) | plan-fit, load with progress and cancel, prepare, state, unload | done |
| 3 (#664) | chat requests, usage, warm-up, request cancel, streaming | done |
| 4 (#665) | distribution: release archives and the `Sharplight.Native` NuGet package per runtime, CI on each runtime, samples | done |
| 5 (#959) | speech recognition models (`task`), live transcription: push audio, partial / final text by callback | done |
| 6 (#982) | whole-recording transcription (`sharplight_model_transcribe`), speech in CI and in the Rust sample | done |
| 7 (#1485) | every task kind loads (`task`); embeddings, reranking, text classification, speech synthesis; task coverage table ("Tasks") | done |
| ABI 2 (#1090) | 0.6: consistent names, no mid-struct `reserved`, flags instead of booleans, process-wide settings in the engine options ([migration.md](migration.md#c-api-abi-2)) | done |
| Python (#2038) | the `sharplight` Python package over this API (`bindings/python`, [python.md](python.md)), wheels with the library per runtime | first part done |
| Rust (#2089) | the `sharplight-sys` (bindgen, run-time loading) and safe `sharplight` crates over this API (`bindings/rust`, [rust.md](rust.md)) | first part done |
| C++ (#2090, #2116) | header-only C++17 bindings over this API (`bindings/cpp`, CMake target `sharplight::cpp`, [cpp.md](cpp.md)) | complete |
| Node.js, Bun, Deno (#2091, #2094, #2118) | the `sharplight` npm package over this API through koffi (`bindings/node`, [node.md](node.md)): promises, async-iterable streams and sessions, `AbortSignal`, output buffers | the whole API (packaging: #2119) |

## Build and files

```bash
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out   # linux-arm64, osx-arm64, win-x64, win-arm64; no clang: -p:CppCompilerAndLinker=gcc
packaging/c-api/package.sh linux-x64 out 0.0.0-local dist             # the release package of that runtime (below)
# Linux as released: link against the glibc 2.27 sysroot (needs clang and lld; ~230 MB download, reused), else package.sh refuses the
# build machine's newer glibc (or set GLIBC_MAX):
AOT_SYSROOT=$(python3 -I tools/aot-check/sysroot.py linux-x64 ~/.cache/sharplight-sysroot) \
    bash -c 'source tools/aot-check/publish.sh && RID=linux-x64 publish_aot src/Sharplight.Native out'
tools/c-api-check/run.sh                                              # publish, fail on IL warnings, build and run smoke.c
```

| Platform | Library | Next to it |
| --- | --- | --- |
| Linux | `libSharplight.Native.so` | `libslang-compiler.so`; linux-x64 also `libnvrtc.so.13`, `libnvrtc-builtins.so.13.0` and the CUDA floating-point headers (`cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h` and their `.hpp` parts) |
| macOS | `libSharplight.Native.dylib` (install name `@rpath/...`) | `libslang-compiler.dylib` |
| Windows | `Sharplight.Native.dll`, import library `Sharplight.Native.lib` | `slang-compiler.dll`; win-x64 also `nvrtc64_130_0.dll`, `nvrtc-builtins64_130.dll` and the CUDA floating-point headers |

Slang compiles the GPU kernels. It is looked up in the folder of the Sharplight library first, wherever the host's executable is
(`dladdr` on Linux and macOS, `GetModuleHandleExW` on Windows); the engine logs that folder at debug level
(`Sharplight library folder: ...; Slang next to it: yes`), which the smoke test checks. Without Slang the GPU providers run only the kernels
a package holds (`SHARPLIGHT_KERNEL_COMPILER=off` emulates it), and the engine logs "No kernel compiler: ..." at information level. The library is the composition root: it
references the providers (Metal, Vulkan, CUDA on linux-x64 / win-x64, CPU), the GGUF and `.slm` importers and `Sharplight.Hosting`, and holds no engine logic of its own.

NVRTC (#1120), NVIDIA's runtime compiler, turns the CUDA provider's kernels into device code; it and the floating-point headers it compiles
against are NVIDIA redistributables (CUDA Toolkit EULA, Attachment A; `licenses/LICENSE-NVIDIA-CUDA.txt`). They are found the same way, in the
folder of the library (the debug line then ends in `; NVRTC next to it: yes`), unless `SHARPLIGHT_CUDA_RUNTIME_DIR` names another folder with
them. Without NVRTC the CUDA provider runs only models precompiled for the GPU (`sharplight_model_prepare` on a machine with NVRTC); nothing
else of CUDA comes with the package: the NVIDIA driver (`libcuda.so.1`, `nvcuda.dll`, CUDA 13.0 or newer) provides the rest, and no CUDA
toolkit is needed. cuBLASLt is not shipped (about 500 MB); `SHARPLIGHT_CUDA_BLAS_DIR` can name a folder with `libcublasLt.so.13` /
`cublasLt64_13.dll` (docs/cuda.md).

## Distribution

Every runtime is built, packaged and tested on its own runner by `.github/workflows/c-api.yml`:

| Runtime | Runner | Providers | Smoke test devices |
| --- | --- | --- | --- |
| `linux-x64` | ubuntu-24.04 | Vulkan, CUDA (#1120, with NVRTC), CPU | CPU, Vulkan (lavapipe); CUDA checked on an RTX 4090 (#1120), no NVIDIA GPU on the runner |
| `linux-arm64` | ubuntu-24.04-arm | Vulkan, CPU | CPU, Vulkan (lavapipe with `LP_NATIVE_VECTOR_WIDTH=256`: at its native 128 bits its subgroups are 4 lanes, the provider needs 8, #716; both runs green since run 46802884534, #754) |
| `osx-arm64` | macos-15 | Metal, CPU (no MoltenVK, #661) | Metal, CPU; signed with the hardened runtime, no `allow-jit` |
| `win-x64` | windows-latest | Vulkan, CUDA (#1120, with NVRTC), CPU | CPU |
| `win-arm64` | windows-11-arm | Vulkan, CPU | CPU |
| `linux-bionic-arm64` | ubuntu-24.04 (NDK), checked on ubuntu-24.04-arm | CPU (the library alone, no Slang; opt-in Slang below) | CPU, in Android's user space (termux-docker) |
| `linux-bionic-x64` | ubuntu-24.04 (NDK) | CPU (x86-64-v2, no Slang) | CPU, in Android's user space (termux-docker) |

The Android rows (#708, [android.md](android.md) "Build") come from `.github/workflows/android.yml`, which c-api.yml calls as its
`android` job (`workflow_call` with `packages-only`: the NDK build, the package and the container checks; the sample app and the emulator run
in android.yml's own runs) so that only packages that passed their checks ship (#799). `linux-bionic-x64` ships too: emulators, Chromebooks
(ARC / ARCVM) and other x86_64 Android devices. Without Slang, Vulkan there runs only models precompiled with
`sharplight-convert precompile x.slm --profile vulkan:android-*` and fails other loads with a message saying so ([android.md](android.md)
"Vulkan kernels on the device", #798). Slang built for Android ships separately and opt-in (#1114, below), so the default Android packages
stay the library alone.

The Linux builds link against an older sysroot than the runner's (below, #697). Each build is shipped two ways, with the same files:

- **Release assets** (GitHub release `v<version>`, release branches only): `sharplight-c-<version>-<rid>.tar.gz` (`.zip` on Windows)
  with `include/sharplight.h`, the header-only C++ bindings in `include/sharplight/*.hpp` ([cpp.md](cpp.md), #2117), `lib/` (the table
  above), a CMake package config in `lib/cmake/Sharplight/` (`find_package(Sharplight)` on the unpacked folder: targets `sharplight::native`
  and `sharplight::cpp`, `sharplight_copy_runtime(target)`), `LICENSE`, `THIRD-PARTY-NOTICES.md`, `licenses/` and a `README.md`; the debug
  information (`.dbg`, `.dSYM`, `.pdb`) in `sharplight-c-<version>-<rid>-symbols.*`. Every pushed commit has them as workflow artifacts
  `c-api-<rid>`.
- **NuGet package `Sharplight.Native`** (nuget.org from release branches; from `main` a daily nuget.org alpha `0.X.0-alpha.<height>` and every
  green push on the GitHub Packages prerelease feed, docs/releasing.md "Prerelease feed"):
  `runtimes/<rid>/native/` holds the library and Slang (Android: the library alone), `build/native/include/sharplight.h` the header, `build/native/include/sharplight/*.hpp` the C++ bindings, `build/native/lib/win-x64/` and
  `build/native/lib/win-arm64/` the import libraries (`Sharplight.Native.lib`: the linker writes it next to the DLL, the project's
  `PublishImportLibrary` target copies it into the publish folder, #696). Packed by `packaging/c-api/Sharplight.Native.Package.csproj` from the seven packages (`packaging/c-api/pack-nuget.sh <archives> <out> [version]`); the `nuget` job fails when a runtime's `native/` folder, an import library or the header is missing, or an Android folder holds more than `libSharplight.Native.so`, and lists the package's files in an "aot-step nuget" notice (#754). CI results without a token: `bench/arm64/read_ci_results.py --workflow c-api.yml --aot` (step notices, the lavapipe device and subgroup size per Linux runtime as "c-api <rid>" notices).
  .NET for Android apps (`android-arm64` / `android-x64`) need no folder of their own: NuGet's RID graph takes `android-<arch>` to
  `linux-bionic-<arch>` and only then to `linux-<arch>`, and takes the nearest folder whole (checked with a restore of the packed package, #799).
  The daily nuget.org alpha (#1074, #1265, job `nightly-pack`; pushed by `prerelease.yml`'s `nuget-org-relay`, #1386) is event-driven: the first green `c-api.yml` push run
  of `main` once nuget.org has no `Sharplight.Native` alpha from the last 20 h repacks its own `c-api-<rid>` archives with the version
  `tools/prerelease-target.sh` gives its commit, the same `0.X.0-alpha.<height>` scheme as the managed packages (`prerelease.yml`), and
  hands it to `prerelease.yml`, which pushes it after a recheck (docs/releasing.md "nuget.org publishing"). The 03:47 UTC schedule (fallback) and *Run workflow* → *nuget-org-prerelease* `dry-run` / `publish` build
  nothing and repack the newest green push run's archives. Skipped when nuget.org has that version already; fails above nuget.org's 250 MB limit.
  Without the Android folders such an app would have received linux-arm64's glibc library and Slang, which cannot load there. An Android app
  normally uses the managed packages instead (android.md "Build"); the C API in an APK is for apps whose code calls C (JNI, Rust, Flutter FFI).
- **Opt-in: Slang built for Android** (#849, #1114, [android.md](android.md) "Shipping the Android Slang"), so the Vulkan provider can
  compile kernels on the device (GGUF / ONNX on the phone's GPU without a precompile step). ~26 MB (arm64) / ~30 MB (x64) per ABI, so it is
  not in the default packages:
  - release assets `sharplight-c-<version>-linux-bionic-arm64-slang.tar.gz` / `-linux-bionic-x64-slang.tar.gz` (`lib/libslang-compiler.so`,
    `BUILD-INFO.txt`, `licenses/`, `THIRD-PARTY-NOTICES.md`; `packaging/c-api/package-slang-android.sh`): copy `lib/libslang-compiler.so`
    next to `libSharplight.Native.so`;
  - NuGet package `Sharplight.Native.KernelCompiler.Android` (`runtimes/linux-bionic-arm64/native/libslang-compiler.so` and `-x64`, same
    feeds and versions as `Sharplight.Native`): NuGet unions native assets across packages, so it puts the file next to
    `Sharplight.Native`'s library. A .NET for Android app of the managed packages references it next to Sharplight.Vulkan (Sharplight.Shaders
    drops SlangShaderSharp's glibc libraries from `android-*` builds).

  Built by android.yml's `slang` job (`tools/android-check/build-slang.sh`, NDK r28, API 28, cached by Slang version, NDK revision and
  script) and checked there: the container jobs compare its SPIR-V with the desktop Slang's on a sample of the Android profiles' kernels.
  The `nuget` job packs the package from the archives (`pack-nuget.sh`; `CAPI_REQUIRE_SLANG_ANDROID=false` makes it optional, as for the
  nightly repack of runs that predate it). Needs Android 9 (API 28, Slang calls `posix_spawn`); on older devices it does not load and the
  provider runs precompiled kernels only.

`packaging/c-api/package.sh` builds a package from a publish folder and fails when the publish has a file it does not list (a new native
dependency is added there on purpose), when MoltenVK comes along, when a binary is not built for the runtime's architecture, when a Linux
binary needs a newer glibc than `GLIBC_MAX` (2.34), when a macOS binary links anything but the system and its own folder, or a Windows DLL
needs the Visual C++ redistributable. The smoke test then runs against the package's `lib/`
(`C_API_LIB`), not the publish folder, and the Rust sample (`samples/c-api/rust`) answers with it.

Requirements of the binaries:

- **No JIT, no .NET runtime, no ICU.** The library is NativeAOT-compiled with `InvariantGlobalization=true`; tokenization and
  normalization give the same results as with ICU ([native-aot.md](native-aot.md) "Globalization (ICU)", #646).
- **x86-64: AVX2** (`IlcInstructionSet=x86-64-v3`, set by `Sharplight.Cpu.targets`; [native-aot.md](native-aot.md) "CPU instruction
  set"). A CPU without AVX2 cannot load the library; AVX-512 is not used (an `x86-64-v4` build would need a CPU with it).
- **Linux:** glibc 2.34 or newer and `libstdc++` with `GLIBCXX_3.4.29` (GCC 11), both for Slang: RHEL 9, Ubuntu 22.04, Debian 12 or newer.
  The library itself needs only glibc 2.27: CI links it against the sysroot .NET is built with (Ubuntu 18.04, the `/crossrootfs/<arch>`
  layer of `mcr.microsoft.com/dotnet-buildtools/prereqs:azurelinux-3.0-net11.0-cross-<amd64|arm64>`, fetched without Docker by
  `tools/aot-check/sysroot.py`, `AOT_SYSROOT` in `tools/aot-check/publish.sh`: `-p:SysRoot=... -p:LinkerFlavor=lld` with the runner's own
  clang and lld). A build against the runner's glibc would need 2.38 on ubuntu-24.04 (`fmod` / `fmodf`, #696) and 2.43 on Fedora 44 (`coshf`). The package
  step prints the newest glibc symbol version each binary needs and the package's; run 46801555985 (#716), the same on linux-x64 and
  linux-arm64:

  | Binary | Needs |
  | --- | --- |
  | `libSharplight.Native.so` | `GLIBC_2.27` |
  | `libslang-compiler.so` | `GLIBC_2.34` |

  Slang is not a link-time dependency: the library loads it from its own folder (`NativeLibraries`) when the Vulkan provider first
  compiles kernels. The package's promise is 2.34 all the same; a CPU-only run on an older glibc is untested and unsupported. The `floor` job of c-api.yml runs the linux-x64 package's C smoke test on the CPU in `almalinux:9` (RHEL 9, glibc 2.34)
  and `ubuntu:22.04` containers (#706); first green in run 46802884534 (#754: AlmaLinux 9.9 with glibc 2.34, Ubuntu 22.04.5 with glibc 2.35, no extra library needed). Vulkan GPUs need the system's Vulkan loader and driver.
- **Arm64 (linux-arm64, win-arm64): ARMv8.0** with Advanced SIMD, ILC's default Arm64 instruction set (`Sharplight.Cpu.targets` sets none
  there). The `sdot` dot-product kernels (`neondot` tier) are a run-time check in that build, not compiled out: CPUs with dot products
  (ARMv8.2+ with dotprod: Neoverse, Snapdragon X, Cortex-A55 / A76 and later) use them, older cores (Cortex-A53 / A72) run the `neon` tier
  ([native-aot.md](native-aot.md) "CPU instruction set", #707). linux-arm64 is built on the native runner against the arm64 sysroot.
- **macOS:** Apple silicon; Metal comes with the system. The library and Slang are signed ad hoc as built. Signing and notarization are the
  host's: sign every Mach-O file of `lib/` and the executable with a Developer ID and `codesign --options runtime` (hardened runtime);
  none needs `com.apple.security.cs.allow-jit` or `allow-unsigned-executable-memory`. With a Developer ID no entitlement is needed;
  the CI check signs ad hoc and therefore adds `disable-library-validation` (ad hoc signatures have no Team ID,
  [native-aot.md](native-aot.md) "macOS: hardened runtime").
  Checked on the Mac mini (#695, macOS 27.2.1, Apple M6) with the package that `package.sh` builds: the smoke test passes on Metal and CPU
  with an unsigned host and the libraries as shipped. It also passes with the host and `lib/` re-signed ad hoc with the hardened runtime
  and `disable-library-validation`. In both cases Metal compiles its kernels through the Slang next to the library, and the library finds
  its folder (`dladdr`) while the host lives in another folder. With the hardened runtime and no entitlement (`AOT_CODESIGN=none`), dyld
  refuses `libSharplight.Native.dylib` itself before `main` runs ("mapping process and mapped file (non-platform) have different Team
  IDs"). Slang is never reached. So a hardened host must sign the library and Slang with its own Team ID, or carry
  `disable-library-validation`. The Rust and C samples run on Metal against the same package.
- **Windows:** Windows 10 or newer. No Visual C++ redistributable: the package step fails when a DLL imports `vcruntime*` / `msvcp*`
  (Slang imports only system DLLs; the Universal CRT is part of Windows 10).

Samples: `samples/c-api/c/chat.c` (one question) and `samples/c-api/rust` (hand-written bindings without crates, a JSON-schema answer, a
streamed answer cancelled from its callback), built against a package as in `samples/c-api/README.md`. The Rust crates for applications are `bindings/rust` ([rust.md](rust.md)), the C++ bindings `bindings/cpp` ([cpp.md](cpp.md)), the Node.js package `bindings/node` ([node.md](node.md)).

## Versions

- `sharplight_abi_version()` is the number of the binary interface, `SHARPLIGHT_ABI_VERSION` in the header. **Check it first.** It changes
  only when hosts built with an older header would break (a changed signature, struct field, constant or meaning). It is 2 since
  Sharplight 0.6 (#1090: every rename and moved field is in [migration.md](migration.md#c-api-abi-2), "C API (ABI 2)"); until 1.0 a minor
  version may raise it again, after 1.0 only a major version.
- `sharplight_engine_create` also compares `options.abi_version` and refuses a mismatch with `SHARPLIGHT_ERROR_ABI_MISMATCH` and a message
  that names both numbers.
- `sharplight_version()` is the Sharplight version with the commit (`0.5.324-alpha+67eea8bf11`), for logs.
- Additions keep the ABI number: new functions, new constants, new fields at the **end** of structs. Hosts must accept unknown
  statuses, log levels, device kinds and features.
- Every struct starts with `struct_size`:
  - Options (host to library): the host sets `sizeof`. Fields the host does not know read as 0, and 0 always means the default. Fields
    the library does not know must be 0, else the call fails with `SHARPLIGHT_ERROR_INVALID_ARGUMENT` (the library is older than
    the host's header).
  - Results (library to host): read only fields below `struct_size`. Walk arrays with their stride (`sharplight_device_at`).
- C has no name mangling, so a missing function shows when the host resolves it (at load time, or `dlsym` returning NULL).

## Strings, memory, ownership

- All strings are NUL-terminated UTF-8 in both directions, file paths included (on Windows too). Input that is not valid UTF-8 is an
  invalid argument.
- The library copies its arguments. Nothing the host passes has to outlive the call, except the callbacks and their `user_data`, which
  live until `sharplight_engine_destroy` returns.
- Every result (error messages, lists, structs) is **one** allocation, released with one `sharplight_free`. The strings and arrays in it
  belong to it, except the large arrays a host placed with an output allocator ("Output buffers" below), which are the host's. Results do
  not depend on the engine and may outlive it. Engines are released with `sharplight_engine_destroy`.
- Ownership of every out parameter is stated in `sharplight.h` above its type: owned results say "one sharplight_free() releases it",
  handles name their `_destroy` / `_finish` function. What a callback receives (text pieces, audio chunks, progress, previews, transcript
  updates) is borrowed: valid during that call only; copy what you keep. `tools/c-api-check/check-ownership.py` (run by `run.sh`) fails on an
  out-parameter type whose comment says neither (#1518).
- The results of `sharplight_version` and `sharplight_status_name` are static: never free them.
- Handles (engines, models, cancellations) are opaque numbers that are never reused, also across kinds: a stale or foreign handle fails
  with an invalid argument, it does not crash.

## Output buffers

Functions with large results take an optional `const sharplight_output_allocator *output` in their options (#1518): with it, the large
arrays of the result go into memory the host provides instead of the result's own allocation, so a host can synthesize straight into its
audio ring, decode pixels into its texture staging memory or embed into its tensor / numpy / `Vec` storage without another copy.

```c
typedef void *(*sharplight_allocate_callback)(void *user_data, size_t size, size_t alignment);
typedef struct sharplight_output_allocator {
    uint32_t struct_size;                  /* sizeof(sharplight_output_allocator) */
    uint32_t reserved;                     /* 0 */
    sharplight_allocate_callback allocate; /* not NULL */
    void *user_data;
} sharplight_output_allocator;
```

| Options | Arrays placed with the allocator |
| --- | --- |
| `sharplight_speech_options` | `sharplight_speech_result.samples` |
| `sharplight_music_options`, `sharplight_audio_generation_options`, `sharplight_audio_codec_options` (decode) | `sharplight_audio_result.samples` |
| `sharplight_separation_options` | each stem's `samples` |
| `sharplight_image_generation_options` | each image's `pixels` |
| `sharplight_video_generation_options`, `sharplight_video_enhancement_options` | each frame's `pixels`, `audio_samples` |
| `sharplight_embedding_options`, `sharplight_audio_embedding_options` | `sharplight_embedding_result.embeddings` |
| `sharplight_multi_vector_options` | `sharplight_multi_vector_result` vectors |
| `sharplight_mesh_generation_options` | `sharplight_mesh_result.positions`, `normals`, `colors`, `indices`, `glb` (#1531) |
| `sharplight_vision_options` | image embeddings; depth `values`; segmentation and detection mask `pixels`; semantic `classes`, `logits`, `alpha`; the upscaled image's `pixels` |

- `allocate` is called during the call (on the calling thread or one of the engine's), once per array, after the model has run and
  before the result is written; never for an empty array (its pointer is NULL). Exception (#1531): `sharplight_model_embed` on a pooled
  model (one vector per text) knows the size up front (`count` x `dimensions` or the model's dimensions), so it allocates before the model
  runs and the model writes its vectors straight into that memory; a refusal then fails the call without running the model. It returns `size` bytes aligned to `alignment` (1, 4 or 8;
  the library fills every byte), or NULL: the call then fails with `SHARPLIGHT_ERROR_OUT_OF_MEMORY` and has no result. A misaligned pointer is
  `SHARPLIGHT_ERROR_INVALID_ARGUMENT`. Like every callback it must not call the API (except the functions callbacks may call) and must not
  unwind.
- The placed arrays belong to the host: `sharplight_free` of the result releases the struct, its strings and small arrays (token counts,
  offsets, label lists), not them. Release them the way `allocate` allocated them. When a call fails after `allocate` was called, nothing
  points to that memory any more: the host releases it too (an arena per call or a pool makes that trivial).
- An allocator with `allocate` NULL, `reserved` not 0 or a wrong `struct_size` is `SHARPLIGHT_ERROR_INVALID_ARGUMENT`, checked before the
  model runs. NULL `output` keeps the one-allocation result.

Why an allocator and not `..._into(buffer, capacity, *written)` functions with a size query: most large results have a size known only
after the model has run (speech and music length, the number of masks, stems or frames), so a too-small buffer would mean running the model
again. The allocator is asked once the size is known, works the same for every result kind and keeps one function per task.

Inside the library (#1518) the result writers copy straight from the engine's results into the result or the host's memory
(`NativeBlock.ReserveOutput`); text embeddings of pooled models and mesh GLB files are not even copied (#1531): the embedder writes the
vectors into the reserved matrix (`ITextEmbedder.EmbedIntoAsync` over a `NativeMemoryManager<float>`) and the GLB is laid out first
(`MeshFiles.GlbLayout`, size known before writing) and written in place; streamed speech is written piece by piece instead of being concatenated into a managed array first (a 10 s
answer at 24 kHz: 872 B of managed allocations per call instead of more than 960 KB), masks are written as gray pixels without a byte
array per mask, and the recordings of one-shot calls (`sharplight_model_transcribe`, voice activity, audio embedding / classification,
separation, codec encode) are copied into pooled buffers returned when the call is done. Recordings pushed to live transcriptions and
conversations stay plain copies: the engine keeps them after the call.

## Errors

Functions that can fail return a `sharplight_status` and take `char **error` last (may be NULL). On success `*error` is NULL; on failure it
is a message for logs, in English, to be freed. Other out parameters are NULL on failure. There is no thread-local last error, so
results may be read on any thread.

| Status | Meaning |
| --- | --- |
| `INVALID_ARGUMENT` | NULL, unknown or malformed argument; unknown device or provider; stale handle |
| `ABI_MISMATCH` | the host was built for another ABI |
| `INVALID_STATE` | called from a callback, or the engine is being destroyed |
| `FILE` | file or folder missing, unreadable, not writable |
| `MODEL_UNSUPPORTED` | format, architecture or weights not supported, or the file is damaged |
| `OUT_OF_MEMORY` | the model does not fit, or the device or host is out of memory |
| `DEVICE_LOST` | the driver lost the device; `sharplight_engine_get_restart_required` tells whether to reload or restart the process ("Device loss") |
| `CANCELLED` | cancelled by the host |
| `INTERNAL` | anything else; the message names the exception |

No .NET exception crosses the boundary: every export catches. What remains are failures .NET itself ends the process for (stack
overflow, a corrupted heap, an exception on a thread of a driver), which is why hosts that must survive them load the library in a
worker process. In the code an export is a body in `Exports.Guard`; `NativeErrors` maps exceptions to statuses.

## Threads and callbacks

- Every function may be called from any thread, at the same time, including threads .NET has never seen. The first call starts
  the runtime (no separate initialization).
- `sharplight_engine_destroy` waits for the calls running on the engine; calls that start meanwhile fail with `INVALID_STATE`.
- The log callback comes on any thread: the caller's, or one of the engine's. Several may run at once. After
  `sharplight_engine_destroy` has returned it is not called again.
- A callback must return quickly, must not wait for another thread that uses the API, must not unwind into the library (in Rust:
  `catch_unwind`), and may only call `sharplight_free`, the three functions without an engine and `sharplight_cancellation_cancel`.
  Others fail with `INVALID_STATE`.
- Do not call the API after `main` returned (static destructors, `atexit` handlers): the runtime detaches the main thread when its
  thread-local objects are destroyed, before static destructors run, and a call afterwards aborts the process (`RhFailFast`, seen on
  osx-arm64, #2090). Destroy engines before `main` returns, or leave them to the operating system at exit, as the C++ bindings do.
- Progress callbacks come one at a time per call, on the engine's threads, and never after the function they were passed to returned.
  Text callbacks (`on_text` of a chat request) come on the thread that called `sharplight_model_chat`, one at a time.
- The library cannot be unloaded: NativeAOT does not support `dlclose` / `FreeLibrary`. It installs handlers for hardware faults
  (SIGSEGV, SIGFPE) that pass on faults outside its own code to the handlers installed before.
- Several engines may exist at once; GPU devices are not shared between them, the CPU kernels' threads, the feature toggles
  (`SHARPLIGHT_*` switches) and the device settings of the engine options are process-wide ("Process-wide settings").

## Engine

`sharplight_engine_create` takes:

- `storage_root` (required, absolute): the folder of everything the engine writes (compiled kernels in `cache/artifacts`, kernel sources
  in `cache/shaders`). `SHARPLIGHT_HOME`, `SHARPLIGHT_COMPILATION_CACHE`, a portable marker and the `storage.json` of an installed Studio
  have no influence. Several engines and processes may share a root.
- `providers`: which of `metal`, `vulkan`, `cuda`, `webgpu` and `cpu` to register, all but `webgpu` by default (`cuda` only in the linux-x64 and win-x64
  libraries; elsewhere it is `INVALID_ARGUMENT` like any unknown name). `webgpu` (#2132) is registered only when named: it needs a `webgpu.h`
  library (wgpu-native or Dawn, `SHARPLIGHT_WEBGPU_LIBRARY` or next to the library; the archives do not bundle it, the
  `Sharplight.WebGpu.Runtime` NuGet package has wgpu-native per runtime) and lists the GPU Vulkan lists too, so select
  `webgpu:0` for it ([notes/webgpu.md](notes/webgpu.md)). A provider without a driver is not an error: it lists no
  devices, and the reason is logged. The order is fixed (the one above), not the host's. On an NVIDIA GPU both Vulkan (`vulkan:N`) and
  CUDA (`cuda:N`, same `uuid`) list the device; `auto` and `gpu` choose Vulkan, as the CLI and Studio do ([cuda.md](cuda.md) "Provider
  selection"). Select `cuda:N` (or `cuda`) for CUDA, or register `cuda` without `vulkan`.
- `log_callback`, `log_user_data`, `log_level`: with a callback nothing the engine says goes to stderr. That includes the lines of the diagnostic
  switches (`SHARPLIGHT_LOAD_TIMING=1` and others), which arrive at debug level with the category `diagnostics`; they carry no engine, so
  every engine with a callback gets them. Drivers and Slang may still write to stderr on their own. Without a callback the messages of
  `log_level` and above go to stderr. `log_level` is one of `SHARPLIGHT_LOG_TRACE` (1) to `SHARPLIGHT_LOG_ERROR` (5);
  `SHARPLIGHT_ENGINE_OPTIONS_INIT` sets `SHARPLIGHT_LOG_INFO`, and 0 is refused (`INVALID_ARGUMENT`).
- the process-wide settings below.

Creating an engine opens no device.

### Process-wide settings

A host that cannot set environment variables for itself (a library inside another program, an Android app) passes these in the
engine options. They are the settings the engine otherwise reads from the environment, and like those they hold for the whole
process, not for one engine:

| Field | Environment variable | |
| --- | --- | --- |
| `vulkan_library` | `SHARPLIGHT_VULKAN_LIBRARY` | macOS and Android: the Vulkan library to load (e.g. the Vulkan SDK's `libvulkan.1.dylib`); NULL = MoltenVK next to the library / the system's `libvulkan.so` |
| `vulkan_devices`, `vulkan_device_count` | `SHARPLIGHT_VK_DEVICES` | list only the Vulkan devices with these enumeration indices; NULL / 0 = all |
| `device_memory_limit` | `SHARPLIGHT_LIMIT_DEVICE_MEMORY` | bytes of memory each device may hold: allocations beyond it fail as on a device with that much memory; 0 = all of it |
| `max_allocation` | `SHARPLIGHT_LIMIT_MAX_ALLOCATION` | the largest single device allocation in bytes; 0 = the driver's |
| `feature_toggles`, `feature_toggle_count` | any `SHARPLIGHT_*` switch | `"NAME=VALUE"` strings, with or without the `SHARPLIGHT_` prefix (e.g. `"LIMIT_PINNED_HOST_MEMORY=0"`, `"LOAD_TIMING=1"`) |

- The fields win over the environment. NULL / 0 leaves a setting as it is (the environment's, or what an earlier engine set). A typed
  field and a toggle of the same name in one call are `INVALID_ARGUMENT`, as is a toggle without `=`.
- A setting cannot change once the engine has used it (the toggle registry of .NET, `FeatureToggles`): creating an engine with a value
  other than the one in effect fails with `INVALID_STATE` and changes none of the settings. Give every engine of the process the same
  values, or set them on the first engine only. Settings nothing has read yet may still change.
- `SHARPLIGHT_MALLOC_TRIM_THRESHOLD` stays an environment variable: it is a decision about the C host's heap that should hold from the
  process's first allocation ("Native heap (Linux, #681)" below), and `MallocSpaceEfficient` on macOS is read by the system when the
  process starts.
- .NET has the same settings as `DeviceOptions.MemoryLimits` / `DeviceOptions.FeatureToggles` / `FeatureToggles.Set`.

## Devices

`sharplight_engine_get_devices` lists the devices of the available providers, GPUs first, without opening them: id (`provider:index`), provider,
name, kind (discrete, integrated, virtual GPU, CPU, other), vendor, driver, UUID, total and free memory, features, capabilities. `free_memory_is_exact`
is 0 when the figure was not measured.
Capabilities (#2395; read them only when `struct_size` covers them) are the provider's informational details: `capability_count` names in
`capability_names`, sorted, each with its value at the same index of `capability_values` — Vulkan's `api_version` / `subgroup_size` / ...,
the CPU's `isa` / `threads` / ... and `native_cpu_library`: "loaded" when the CPU provider's native kernel library (`libsharplight_cpu`,
Apple SME / Intel AMX) was loaded from beside the Sharplight library, otherwise why not (no capability where the platform has no such
library). Names and values may change between versions; hosts look a name up and accept unknown ones. The bindings expose them as
`Device.capabilities` (Python dict, Node.js object, Rust `BTreeMap`, C++ `std::map`). The same GPU can be listed by several providers; its `uuid` is then the same.
A software Vulkan device (llvmpipe) has the kind CPU, and is not the CPU provider's device.

`sharplight_engine_select_device` resolves one selection, the same syntax loading uses: `auto` (or NULL), `gpu`, `cpu`, a provider name, a GPU
index or an id. `auto` prefers discrete over integrated GPUs, then the most free memory, and falls back to the CPU; for that it opens the
GPUs it compares. It does not know a model: loading with `auto` may choose differently when the model does not fit.
The chosen device is logged.

### Device loss

`SHARPLIGHT_ERROR_DEVICE_LOST` (from a load, a chat request or a warm-up) does not say whether the device can be used again in this
process. `sharplight_engine_get_restart_required(engine, &result, &error)` does (#757; .NET: `ModelHost.RestartRequired`,
`DeviceLostException.RequiresRestart`, #744). It opens nothing and may be called any time:

- `restart_required` 0: the loss is recoverable. The engine unloads the model and opens the device again; unload and load the model
  (or destroy the engine and create a new one) and it serves again.
- `restart_required` 1: the driver refuses the device for the rest of the process (a sticky error).
  The models of `device_id` fail every request, and a new engine in the same process cannot use the device either: restart the process
  (a host that must not restart runs the library in a worker process). `reason` is the driver's message, `device_count` the number of
  devices with such a loss. Once set it stays set for the engine.

Only drivers that report it set it: the CUDA provider (linux-x64, win-x64; #1120). A CUDA "sticky" error (an illegal address, a
trap, a misaligned address, a launch failure, ...; `CudaApi.LeavesContextUnusable`) is a device loss: the request fails with
`DEVICE_LOST` and the engine opens the device again, resetting CUDA's primary context. NVIDIA documents that these errors need a new
process, and real GPUs keep them after the reset (#690): the reopen then fails with `DEVICE_LOST` too, and from that moment
`restart_required` is 1 with `device_id` `cuda:N` and the driver's error as `reason`. So after a CUDA `DEVICE_LOST`, try one reload (the
model's next load or request); when that fails, or `restart_required` is 1, restart the process. Other CUDA failures fail the request
without a loss. Metal, Vulkan and CPU losses are recoverable as far as Sharplight knows: with those providers the result stays 0.

## Models

A model is created from `sharplight_model_options` and loaded and unloaded explicitly; between those it is a handle that holds nothing.

| Option | Default (0 / NULL) | |
| --- | --- | --- |
| `path` | required | `.gguf` or `.slm`; plan-fit also takes the start of a file |
| `device` | `auto` | the syntax of `sharplight_engine_select_device` |
| `context_length` | 4096 | tokens per sequence |
| `slots` | 1 | concurrent requests (independent sessions), fixed at load; more than one serves several callers at once |
| `kv_tokens` | every slot's full context | the KV budget of the batching engine (ignored by the default sequential engine), fixed at load |
| `kv_type` | the model's (f16) | `f16`, `bf16`, `q8_0`, ...; an unknown name is `INVALID_ARGUMENT` |
| `batch_tokens` | automatic | prompt tokens per step |
| `flags` | 0 | `SHARPLIGHT_MODEL_CPU_OFFLOAD`: layers that do not fit run on the CPU |
| `projector` | found next to the model | vision projector (mmproj) |
| `image_tokens` | the model's own budget (at most 1,024) | vision chat models: the most tokens one image becomes, the bound the vision encoder is compiled for (#2704; hosting's `imageTokens`); fixed at load. Raise it for document pages |
| `default_image_tokens` | the compiled bound | vision chat models: the budget of image parts with `image_tokens` 0 (#2704; hosting's `defaultImageTokens`), within the bound |
| `task` | `chat` | any task kind of the engine ("Tasks"), e.g. `speech-recognition`, `text-embedding`, `speech-synthesis`; an unknown name is `INVALID_ARGUMENT` (the message lists the known ones) |

Speculative decoding (prompt lookup, draft heads) is a Sharplight Server feature (#1947): the C API has no option for it, and the sequential engine decodes one token per step.

The engine keeps 1 GiB of every device free for other applications (the reserve) and plans against the memory that is **free now**,
not the installed memory (`FitMemoryMode.Available`, #642).

### Plan-fit

`sharplight_engine_plan_fit` answers whether a model with these options fits, without opening a device or loading anything. It reads
only the description at the start of the file, so the first megabytes of a download are enough (#641). The result has the verdict
(fits, fits after unloading other models of the engine, needs CPU offload, does not fit), whether a load with these options succeeds,
the bytes the model needs on the device (weights, KV cache, activations), the device's free and total memory and the reserve, and the
device it would load on (`auto` resolved).

### Precompile

`sharplight_engine_precompile` compiles a model for the device it would load on, with exactly these options (context, slots, KV pool and
type change the kernels), and stores both stages where a later load finds them:

1. Kernels (portable code: SPIR-V, MSL, PTX), compiled by Slang on a compile-only device of the device's profile.
2. Device programs: Vulkan pipeline binaries per kernel (or the driver's pipeline cache), a Metal binary archive, CUDA cubins.

By default into the engine's artifact store (`cache/artifacts` under the storage root), which works for GGUF files too; with
`SHARPLIGHT_PRECOMPILE_INTO_PACKAGE` into the model's `.slm` package. No weights are uploaded. Devices it had to open, the Slang sessions
(about 190 MB each) and the freed native heap are released before it returns, so a worker process that only prepares stays small (on macOS
only when it was started with `MallocSpaceEfficient=1`: see "Native heap (macOS, #809)" below). The
result counts kernels (compiled now / stored already), device programs (stored already; -1 where the driver's own cache does not tell)
and the time of each stage. A second prepare of the same model and options compiles nothing. On the CPU there is nothing to prepare
(0 kernels). On Metal the pipelines are merged into the device's archive in the artifact store (#655), next to those of other models.

### Load, progress, cancellation

`sharplight_model_load` blocks until the model is loaded; it is a no-op when it is, and a second caller during a load waits for it.
Slots and the KV pool are allocated now. The progress callback (in `sharplight_load_options`, and in `sharplight_precompile_options` for a precompile) gets phases that
overlap and each rise to their total:

| Phase | Numbers |
| --- | --- |
| `READING`, `BUILDING`, `PLACING` | steps |
| `KERNELS` | kernels of a graph segment, `cached` of them found stored (all of them after a prepare) |
| `DEVICE_STAGE` | device programs (pipelines) created |
| `WEIGHTS` | bytes read and copied to the device |
| `READY` | once, last |

A `sharplight_cancellation` passed in the options cancels the call: the load stops at its next check (between kernels, segments,
weight chunks, also while kernels compile), releases what it allocated and returns `CANCELLED`; the model is unloaded again. A
cancellation may be cancelled from any thread, also from the progress callback, and serves any number of calls. Kernels Slang has
already started finish in the background (they are kept in the store).

A load that fails leaves the model `FAILED` with the reason in `sharplight_model_get_info`'s `error`; a new load may be tried. Statuses:
`FILE` (missing file), `MODEL_UNSUPPORTED` (no importer, architecture or weight format; a damaged or truncated file),
`OUT_OF_MEMORY` (does not fit), `CANCELLED`.

### State, unload, idle

`sharplight_model_get_info` returns the state (unloaded, loading, loaded, unloading, failed), the device memory it holds and its estimate,
the device, the time since its last use and running requests. Its `path` is the model file as an absolute path, normalized by the system
(Windows: `D:/models/a.gguf` comes back as `D:\models\a.gguf`; compare paths accordingly). Models are never unloaded by the engine: when to unload an idle model is
the host's decision (an idle timeout is a timer and `sharplight_model_unload`).

`sharplight_model_get_load_statistics` tells how a loaded model was loaded (`sharplight_load_statistics`, summed over its devices; Core's
`ModelLoadStatistics`, docs/model-format.md "Stale artifacts"): the wall time of each phase (reading, building, placing, compiling,
device compiling, uploading; phases overlap), the kernels it needed and how many came from stored code, the device programs created and
how many from stored device code, stored device code that was refused (another driver or OS build) and the entries taken from the package's
own artifact sets. A load that compiled what a prepare should have stored shows here. Later compilations of the model add to it; a model
that is not loaded gives `SHARPLIGHT_ERROR_INVALID_STATE`.

`sharplight_model_unload` cancels a load in progress, lets running requests finish for up to `drain_ms` and cuts them off then, and
returns the model's device memory. When no model of the engine is loaded any more, the engine also closes its devices (driver context,
pipelines, memory pools), releases the compilers' sessions and returns freed memory to the system: an idle engine holds about what a
new one does (macOS: with `MallocSpaceEfficient=1`, below; Metal frees the GPU memory a few seconds after the unload). `sharplight_model_destroy` unloads and releases the handle; destroying the engine cancels its loads and destroys its
models. `drain_ms` is a plain parameter, not an options struct (#1090): an unload reports no progress and cannot be cancelled, so the
drain time is all it takes; anything more would be a new function.

Resident memory of the smoke test's process (`tools/c-api-check/run.sh` with SmolLM2-135M Q8_0, Linux x64, 2 slots, 1024 KV tokens):

| | CPU | Vulkan (llvmpipe) |
| --- | --- | --- |
| engine created, devices listed | 59 MiB | 59 MiB |
| after a cold prepare | 60 MiB (nothing to compile) | 142 MiB |
| loaded | 157 MiB | 700 MiB |
| unloaded | 65 MiB | 179 MiB |

The same test on macOS (#695: Mac mini, Apple M6, macOS 27.2.1, the osx-arm64 release package). Figures are `resident_size` /
`phys_footprint` in MiB. The first figure is from the hardened run (host and `lib/` re-signed with `disable-library-validation`), the
second, in brackets, from the unsigned host. Other agents used the GPU at the same time (4.2 of 12.1 GiB free):

| | CPU | Metal |
| --- | --- | --- |
| engine created, devices listed | 37 / 16 | 37 / 16 |
| after a cold prepare | 38 / 16 (nothing to compile) | 570 / 558 (657 / 553); 71 kernels compiled, 3.6 s (4.1 s) |
| second prepare | 38 / 16 | 492 / 558 (530 / 553); 0 compiled, 87 ms (109 ms) |
| loaded (model 163 / 190 MiB) | 130 / 92 (130 / 92) | 426 / 729 (608 / 726); load 437 ms, 71 of 71 pipelines from device code |
| unloaded | 73 / 57 (73 / 57) | 134 / 577 (293 / 566) |

On Metal, the ~560 MiB of footprint left by the prepare was still there after the load and unload in these runs, as in #684's Qwen3
run below. That is freed malloc memory macOS keeps; a host started with `MallocSpaceEfficient=1` ends near the new engine's level
("Native heap (macOS, #809)" below). The resident figure depends on how many of the Metal and Slang libraries' clean pages macOS keeps.

On a real GPU (#681: NVIDIA RTX PRO 6000 Blackwell, driver 610.57, `vulkan:0`, same options: context 512, 2 slots, 1024 KV tokens q8_0),
process resident MiB; in brackets before #681's heap policy (below):

| | SmolLM2-135M Q8_0 | Qwen3-0.6B Q8_0 | Gemma 3 1B Q8_0 (window KV) |
| --- | --- | --- | --- |
| engine created, devices listed | 155 | 155 | 155 |
| after a cold prepare | 302 (597-637) | 302 (674) | 305 (686) |
| loaded (model resident) | 572 (876-914), model 216 | 1051 (1433), model 815 | 1480 (1873), model 1314 |
| unloaded | 327 (635-676) | 335 (720) | 347 (743) |
| cold prepare: kernels compiled, time | 114 of 122, 3.5 s | 121 of 129, 3.8 s | 112 of 120, 4.0 s |
| second prepare | 0 compiled, 122 of 122 device programs stored, 0.2 s | 0, 129 of 129, 0.26 s | 0, 120 of 120, 0.28 s |
| load after prepare | 283 ms, 122 of 122 kernels cached, all pipelines from device code | 404 ms, 129 of 129 | 512 ms, 120 of 120 |
| cold load (no prepare) | 3525 ms, process 2202 MiB while loaded | 3800 ms, 2692 MiB | 3881 ms, 3276 MiB |

The few kernels a cold prepare does not compile were stored by the cancelled prepare before it. A cold load holds the compilers' Slang
sessions until their idle timeout (5 s), hence its larger process; after an unload it ends where a prepared load does (315-340 MiB).

What stays after an unload is mostly the loaded native libraries (llvmpipe's LLVM alone is 58 MiB; on NVIDIA ~80 MiB of clean code pages
of the driver, Slang and LLVM, which the kernel can reclaim) and the Vulkan instance (process-wide, already there for the device list),
plus ~90 MiB of anonymous memory on the NVIDIA driver. Before #663 a prepare left every Slang session alive (1.4 GB in this test) until
their idle timeout.

**Native heap (Linux, #681).** The driver's and Slang's compile threads allocate in dozens of glibc per-thread arenas (83 in this test).
glibc raises its trim threshold up to 64 MiB whenever a large block it mapped by itself is freed, and an arena only shrinks its top past
that threshold; `malloc_trim` does not shrink arena tops. So after a prepare ~450 MiB that malloc counted as free (`mallinfo2`: 35 MiB in
use, 740 MiB free) stayed resident. The engine therefore fixes glibc's trim threshold at 128 KiB (glibc's default, `mallopt(M_TRIM_THRESHOLD)`)
when the first engine of the process is created, unless the host chose its own thresholds (`MALLOC_TRIM_THRESHOLD_`, `MALLOC_MMAP_THRESHOLD_`,
or `glibc.malloc.trim_threshold` / `mmap_threshold` in `GLIBC_TUNABLES`). `SHARPLIGHT_MALLOC_TRIM_THRESHOLD=<bytes>` sets another value,
`=off` keeps glibc's dynamic threshold. Load and request times did not change measurably. This is process-wide, like the environment
variables it defers to. The smoke test writes `/proc/self/smaps` at its steps with `SHARPLIGHT_SMOKE_SMAPS=<prefix>`.

**Native heap (macOS, #809).** The ~550 MiB of footprint a Metal prepare leaves is memory Slang and the compilers allocated and freed:
after the prepare the default malloc zone has 6 MiB in use and 960 MiB allocated, dirty in its "Malloc Small" (~280 MiB) and
"Malloc Large" (~250 MiB) regions. macOS 27's allocator (xzone malloc) hands freed spans to the kernel's deferred-reclaim ring, and
the kernel drains it only when the system runs short of memory. So the footprint stays until then: a load of a 7 GB model on the
16 GB Mac can be enough pressure, which is why #684's Gemma runs dropped to ~135 MiB and the Qwen3 run did not. `malloc_zone_pressure_relief`
(what the engine's idle path calls) returns 0 bytes on every zone, and so does `malloc_memory_event_handler` with each pressure event. No
in-process call releases the memory. The process environment does, and libmalloc reads it when the process starts: with
`MallocSpaceEfficient=1` (or `MallocLargeCache=0`: 48 / 64 MiB instead of 25 / 40 MiB) freed memory goes back to macOS right away. The library
cannot set this for its host. Start the worker process with it (`env MallocSpaceEfficient=1 ./host`, `environment` of a launchd job,
`ProcessStartInfo.Environment`, or `LSEnvironment` in an app bundle's Info.plist). The engine logs which policy is in effect at debug level
("native heap: ..."). Sharplight's own processes do this themselves (#902): Studio.app through `LSEnvironment`, and Studio as well as the CLI's
`serve` and `run` by relaunching themselves with the variable when neither malloc variable is set (docs/macos.md, "Freed
memory and MallocSpaceEfficient"). The rest of the "unloaded" footprint right after an unload is GPU memory that Metal frees within a few seconds
(the IOAccelerator regions and the graphics ledger: 205-460 MiB at the unload, 4 MiB five seconds later; `currentAllocatedSize` is
already 4 MiB at device close).

**Compile sessions on macOS (#672).** Each Slang compile worker holds a global session (~130-190 MiB of malloc memory) while it
compiles. A worker idle for `SHARPLIGHT_COMPILE_IDLE_MS` (default 5000 ms; negative = never) releases it (#640). A prepare releases them
when it returns (`TrimCompilers`), so the idle timer matters only for loads that compile. A customer's M1 Pro (v0.3.3, sessions kept for the
life of the process) kept ~1.8 GB of "Malloc Small" after a Gemma 4 12B load. The same cold load on the Mac mini (`SHARPLIGHT_SMOKE_NO_PREPARE=1
SHARPLIGHT_SMOKE_IDLE_MS=10000`, context 8192, 8192 KV tokens, 132 kernels compiled, empty compilation cache), in MiB:

| | sessions released (default) | kept (`SHARPLIGHT_COMPILE_IDLE_MS=-1`) | released, `MallocSpaceEfficient=1` | kept, `MallocSpaceEfficient=1` |
| --- | --- | --- | --- | --- |
| loaded: footprint / malloc in use | 1964 / 1098 | 1952 / 1099 | 1840 / 1094 | 1902 / 1095 |
| 2 s later | 1963 / 1090 | 1952 / 1090 | 1833 / 1086 | 1894 / 1086 |
| 10 s later | 1341 / 20 | 1952 / 1090 | 827 / 20 | 1894 / 1086 |
| "Malloc Small" (VM tag 2) dirty + swapped, 10 s later | 433 | 887 | 14 | 824 |

The sessions are released: malloc's live bytes drop from ~1.1 GB to 20 MiB. The allocator returns part of the freed memory by itself
(footprint −620 MiB). The rest stays in the footprint until memory runs short, unless the process started with `MallocSpaceEfficient=1`
(−1 GB, down to the 0.83 GB the model's GPU buffers and file pages need). `malloc_zone_pressure_relief` resolves in `/usr/lib/libSystem.dylib`
and returns 0 bytes, so `NativeHeap.Trim` stays enabled but does nothing (#809). `SlangCompilerMemoryTests.IdleWorkersReleaseTheirGlobalSessions`
checks the release on macOS through `malloc_zone_statistics`' live bytes (6 sessions there: 1060 → 4 MiB) and prints the footprint.

Mac mini (Apple M6, macOS 27.2.1), `tools/c-api-check/run.sh` options as in #684's table below, `phys_footprint` in MiB; "settled" is 5 s
after the unload (`SHARPLIGHT_SMOKE_SETTLE_MS=5000`); in brackets with `MallocSpaceEfficient=1`:

| | Qwen3-0.6B Q8_0 (2 runs each) | Gemma 4 12B QAT q4_0 (context 8192, 8192 KV tokens) |
| --- | --- | --- |
| engine created | 22 (20) | 22 (20) |
| cold prepare | 550-551 (25-26) | 567 (27) |
| loaded after a prepare | 1352-1354 (827-828) | 1356 (815) |
| unloaded after a prepared load, settled | 570-571 (40-41) | 603 (49) |
| loaded cold (no prepare) | 1943 (1843) | 1947 (1822) |
| unloaded after a cold load, settled | 560 (37) | 629 (46) |
| kernel compile of the cold prepare | 1.10-1.11 s (1.25 s) | 1.62 s (1.91 s) |
| cold load (compiles) | 1.55 s (1.78 s) | 2.14 s (2.39 s) |

The space-efficient allocator makes the compile part of a prepare or cold load 10-18 % slower. Prefill and decode times of the smoke test's
requests are the same to within 1 %. `SHARPLIGHT_SMOKE_SMAPS=<prefix>` writes the footprint's parts, the malloc zones and the dirty pages
per VM region tag at each step on macOS too (no task port needed: `vmmap` / `footprint` hang for the agent account on the Mac mini).

**Metal (macOS, #684).** Mac mini, Apple M6 (16 GB unified memory, 12124 MiB GPU working set), macOS 27.2.1, `metal:0`, osx-arm64
NativeAOT library, not signed. The process figures are `resident_size` / `phys_footprint` (what Activity Monitor shows as Memory)
in MiB. Weights are not copied on Metal: the GPU reads the mapped GGUF in place ("uploading 0 ms"). Those clean file-backed pages count in
`resident_size` but not in the footprint, and macOS can drop them under pressure and read them again. Other agents used the machine at the
same time, so the device list's free memory (now exact, `MetalProvider.QueryMemory`) was 6018-9418 MiB at the start of the runs.

| | Qwen3-0.6B Q8_0 (context 512, 2 slots, 1024 KV tokens q8_0) | Gemma 4 12B QAT q4_0, the customer's options (context 8192, 2 slots, 8192 KV tokens q8_0) |
| --- | --- | --- |
| engine created, devices listed | 37 / 16 | 37 / 16 |
| cold prepare | 102 kernels (102 compiled), 3.7 s (kernels 2.2 s, device stage 1.5 s); 1250 / 557 | 140 kernels (134-139 compiled), 3.8-4.6 s (kernels 2.7 s, device stage 1.0-1.9 s); 1062-1284 / 576-578 |
| second prepare | 0 compiled, 0.25 s | 0 compiled, 0.24 s |
| `load` after prepare | 996 ms; 102 of 102 kernels cached, 102 of 102 pipelines from device code | 458 ms with the file in the page cache, 3.3-6.6 s when the 7 GB file is read from disk; 140 of 140 cached, 140 of 140 from device code |
| cold `load` (`SHARPLIGHT_SMOKE_NO_PREPARE=1`) | – | 3687 ms with the file cached (compiling 3.3 s), 3.3-5.3 s otherwise; 0 of 140 cached |
| `loaded` | model 733 MiB (estimated 991); 1254 / 1369 | model 7293 MiB (estimated 7788); 6723-7676 / 1239-1371 after a prepare, 6257-8070 / 1947-2048 after a cold load |
| `unloaded` | 93 / 582 | 89-611 / 133-136 after a prepared load, 861-1174 / 272-735 after a cold load |
| load again in the process | 283-307 ms | 381-433 ms |

- **A prepare removes the kernel compile from the load**: 3.3 s of Metal and Slang compiling for Gemma 4 12B. Reading the model file is the
  rest of a first load. On a Mac where the 7 GB file is not in the page cache, that read takes about as long as the compile, and the
  load runs at disk speed either way. A host that loads right after starting gains the most from preparing at install time and keeping the file
  cached (the same prepare also serves later processes: the artifact store keeps the MSL and one pipeline archive per segment).
- **Prepare and idle footprint**: after a prepare ~560-580 MiB of dirty memory stays in the process. It is freed malloc memory that
  macOS keeps until the system needs it (#809, "Native heap (macOS)" above). That is why an unload returned to ~135 MiB only in the Gemma runs,
  whose 7 GB load put the system under pressure. Started with `MallocSpaceEfficient=1`, the process ends at 25-27 MiB after a prepare and
  37-49 MiB after any unload, prepared or cold. The resident figure is larger because it also counts the Metal and Slang libraries' clean pages.
- **Requests** (Gemma 4 12B, the smoke test's chat): the warm-up prefills 103 tokens in 680 ms, and a second warm-up finds 102 cached (55 ms). The
  schema request (120 prompt tokens, 103 from the cache) prefills in 340 ms. Every smoke check passes on Metal: chat, warm-up, schema, streaming,
  cancellation, concurrent threads (queued beyond the 2 slots) and a request cut off by an unload.
- Measured with `RID=osx-arm64 SHARPLIGHT_SMOKE_MODEL=<gguf> SHARPLIGHT_SMOKE_DEVICE=metal [SHARPLIGHT_SMOKE_CONTEXT=8192
  SHARPLIGHT_SMOKE_KV_TOKENS=8192] [SHARPLIGHT_SMOKE_NO_PREPARE=1] tools/c-api-check/run.sh`. A failed command buffer surfaces as
  `DeviceExecutionException` (an execution failure: the device stays usable) or as `DeviceLostException` (access revoked, device removed),
  checked on a real execution by `MetalCodeTests.FailedCommandBufferOfARealExecutionSurfacesAsADeviceException`.

## Chat requests

`sharplight_model_chat(model, request, &result, &error)` answers a `sharplight_chat_request` on a loaded model and blocks until the
answer is complete. A model that is not loaded fails with `INVALID_STATE`: the call never loads it (loading, and when to do it, is the
host's decision). Requests run on the serving engine (`ModelService` over the model's `IGenerationEngine`, sequential by default), the same path as the HTTP server: any
number of threads may call it at once, the model runs them on its `slots` sessions (one by default, so one request at a time), queues the rest in order (`queue_ms` in the result) and
reports the prompt tokens it reused from a session's previous request (`cached_tokens`).

- **Messages** (`role`, `content`) are rendered with the model's chat template. Since #1492 a message also has `parts`, `tool_calls`,
  `tool_call_id`, `name` and `reasoning`, and the request's `message_size` (= `sizeof(sharplight_chat_message)`, set by
  `SHARPLIGHT_CHAT_REQUEST_INIT`) is the stride of `messages`, so the message struct can grow. A request whose `struct_size` covers
  `message_size` must set it (0 is `INVALID_ARGUMENT`, never a guess); hosts built against an older header pass a shorter request and
  two-pointer messages, which still work. Write messages with designated initializers (`{.role = "user", .content = "Hi"}`):
  positional ones (`{"user", "Hi"}`) trip `-Wmissing-field-initializers` now.
- **Images and audio** (#1492): `parts` (`sharplight_chat_part`, in order) replace `content` with text, image and audio parts. An image
  part carries the encoded file (`data` / `data_size`: PNG, JPEG, WebP, ...; `format` an optional MIME type) and needs a vision model
  loaded with its `projector`; an audio part carries an encoded file (WAV; other formats need a decoder the native library does not
  have) or decoded float samples (`samples`, `frames`, `channels`, `sample_rate`) and needs an audio model (Qwen2.5-Omni, MiniCPM-o
  with its audio projector, ...). The bytes are copied during the call. A picture the decoder cannot read is an error.
- **Image token budgets** (#2383, the C form of #2115's `image_url.detail`): an image part's `image_tokens` is the most tokens the image
  becomes (larger images are scaled down; capped by the model's compiled bound, its own pixel budget of at most 1,024 tokens), `0` the
  model's default (`auto`: the compiled bound), or a level: `SHARPLIGHT_IMAGE_DETAIL_LOW` (256 tokens) or `SHARPLIGHT_IMAGE_DETAIL_HIGH` (the
  compiled bound). Values above `INT32_MAX` other than the two levels, and `image_tokens` on parts that are no image, are `INVALID_ARGUMENT`.
  Towers with a fixed image size or tile grid (CogVLM, PaliGemma, Idefics3, InternVL, MiniCPM-V, LFM2-VL, Llama 4, DeepSeek-OCR) ignore it.
  The field was `reserved` (always 0) before, so the layout and the ABI number are unchanged. The bound itself and the budget of `0`
  are load options (#2704): `sharplight_model_options.image_tokens` / `default_image_tokens` ("Models"); negative values are
  `INVALID_ARGUMENT`. `image_tokens` there took the place of that struct's `reserved` (same offset; `default_image_tokens` and a new
  `reserved` follow, 72 → 80 bytes), so hosts built with the older header keep working. The bindings expose both: an image part's
  `detail` (`auto` / `low` / `high`) and `max_tokens` (which wins), and the two load options (Python `detail=` / `max_tokens` keys and
  `load_model(image_tokens=, default_image_tokens=)`; Node `detail` / `maxTokens`, `imageTokens` / `defaultImageTokens`; C++
  `ChatPart::with_detail` / `with_max_tokens`, `ModelOptions::image_tokens`; Rust `Part::detail` / `Part::max_tokens`,
  `ModelOptions::image_tokens`).
- **Video** (#1500): a `SHARPLIGHT_PART_VIDEO` part's `data` points to a `sharplight_chat_video` (`SHARPLIGHT_CHAT_VIDEO_INIT`): decoded
  frames (`sharplight_image`, any `SHARPLIGHT_PIXEL_*` format, all of one size, in display order) and their `frames_per_second`, sampled
  as the model expects them (Qwen2.5-VL / Omni: 2 frames per second; the frames' rate gives their timestamps). The native library has no
  video decoder (no FFmpeg): decode files in the host. The part's `samples` / `frames` / `channels` / `sample_rate` may carry the
  video's audio track, which models that take audio in video (Qwen2.5-Omni) hear interleaved with the frames;
  `SHARPLIGHT_VIDEO_NO_AUDIO` drops it. A model whose vision tower takes no video refuses the part (`INVALID_ARGUMENT`).
- **Spoken answers** (#1500): with `on_audio` set, the answer is spoken in the chat model's own voice (`ChatSpokenAnswer`, as the HTTP
  API's `"modalities": ["text", "audio"]` without `audio.model`): mono float chunks at the voice's rate (24 kHz) come to `on_audio`
  (`sharplight_audio_chunk`, `start_ms` from the start of the answer) on the calling thread, between the `on_text` calls, and the call
  returns once the audio is complete. `voice` picks one of the model's voices (MiniCPM-o: `default` or a saved voice; Qwen2.5-Omni:
  `Chelsie`, `Ethan`; an unknown one is `INVALID_ARGUMENT`), NULL its default. A model has a voice when its speech models lie beside
  it: through the C API that is a MiniCPM-o 4.5 GGUF with the Hub repo's `tts/` and `token2wav-gguf/` folders (or MiniCPM-o 2.6's
  `tts/` folder), or a `.slm` package with its paired packages `<name>.speech-generator.slm` / `<name>.speech-decoder.slm` beside it
  (#1503: `sharplight-convert convert` writes them for Qwen2.5-Omni; docs/model-format.md "Paired models"). Other models fail with
  `MODEL_UNSUPPORTED`. A cancellation also stops
  the speech of a complete text (`CANCELLED`); a failed speech after a complete text is `INTERNAL`.
- **Tool calling** (#1492): `tools` (`sharplight_tool`: `name`, `description`, `parameters` as a JSON schema object,
  `SHARPLIGHT_TOOL_STRICT`) are offered through the chat template; `tool_choice` is `AUTO` (default), `NONE`, `REQUIRED` or `FUNCTION`
  (`tool_choice_function`: exactly one call of that function, #2725; `REQUIRED` one or more). Forced calls (and strict tools) are enforced by constrained decoding, so even a small model produces a
  well-formed call. The model's calls come back in the result's `tool_calls` (`id`, `name`, `arguments` as a JSON object; read them
  through `sharplight_chat_tool_call_at()`) with `SHARPLIGHT_FINISH_TOOL_CALLS`. Send them back as history: an `assistant` message with
  `tool_calls`, then one `tool` message per call with `tool_call_id` and the result as `content`.
- **Stop strings, penalties, logit bias** (#1492): generation ends where one of `stop` appears (the string is not part of `text`);
  `presence_penalty` / `frequency_penalty` are OpenAI's; `logit_bias` adds a bias to token ids of the model's vocabulary.
- **JSON schema**: `json_schema` is enforced by constrained decoding (a grammar compiled once per schema and cached). By default the
  schema's instruction is also appended to the system message, as `serve` does (#650); `SHARPLIGHT_CHAT_NO_SCHEMA_HINT` leaves the prompt
  unchanged (the grammar still enforces the format). `SHARPLIGHT_CHAT_JSON_OBJECT` asks for any JSON object instead. An invalid schema is
  `INVALID_ARGUMENT`. An answer that ends with `SHARPLIGHT_FINISH_LENGTH` is cut off and its JSON is incomplete: give schema requests
  enough `max_tokens`.
- **Reasoning is off** unless `SHARPLIGHT_CHAT_THINKING` is set (the template's `enable_thinking`, and effort `none` for models that steer
  by it). With it, the reasoning comes back in `reasoning`, never in `text`.
- **Defaults** (`SHARPLIGHT_CHAT_REQUEST_INIT`): `max_tokens` 0 = 1024 tokens (never more than fit into the context; earlier releases'
  library default of "until the context is full" does not apply here), `temperature` 1.0 (the model's distribution, as the HTTP API
  and OpenAI default; 0 = greedy), `top_p` 1, `top_k` 0, `min_p` 0, `repetition_penalty` 1 (all off). The library's `ITextGenerator`
  samples with 0.7 / top-k 40 / top-p 0.95 by default; the C API does not use it. Set the values you want explicitly. A struct zeroed
  by hand (`struct_size` set) samples greedily.
- **Result** (`sharplight_chat_result`, one `sharplight_free`): `text`, `finish_reason` (`STOP`, `LENGTH`, `TIMEOUT` with the text so
  far, `TOOL_CALLS` with `tool_calls`), `prompt_tokens`, `cached_tokens` (of the prompt, from the session's reused context), `generated_tokens`, and the engine's timings
  `queue_ms`, `prefill_ms` (from getting a slot to the first token), `decode_ms`, `total_ms`.
- **Failures are errors** (#660): a generation the device or the sampler fails returns `INTERNAL` with the engine's message, never an
  empty answer. A request cut off by `sharplight_model_unload` (after its `drain_ms`) returns `INVALID_STATE`.
- **Cancel**: a `sharplight_cancellation` in the request ends it at the engine's next step and frees its slot; the call returns
  `CANCELLED` without a result. It may be cancelled from any thread, also from `on_text`.
- **Streaming**: `on_text(user_data, piece)` gets the answer's text as it is generated (the pieces add up to `text`), on the calling
  thread, one call at a time, never after the call returned.

### Warm-up

`sharplight_model_warm_up(model, prefix, &result, &error)` prefills the prompt prefix that requests starting with `prefix`'s messages
share into the session's reusable context, without an answer: typically the system message, with the schema's instruction when `json_schema` is set.
`on_audio` and `voice` are ignored (a spoken answer's prompt differs: its template variables and the voice's system prompt).
The prefix is everything the template renders before the text of a following user message (its turn header included), so later
`sharplight_model_chat` calls with the same leading messages, `json_schema` and flags find it cached (`cached_tokens`). The schema's
grammar is compiled too. The result has `prompt_tokens` (prefilled), `cached_tokens` (found already) and `prefill_ms`; `text` is "".
Sampling fields, `stop`, `max_tokens` and `on_text` are ignored (`tools` count: they are part of the prompt); `cancellation` and `timeout_ms` apply. This replaces the "Hi" request with
`max_tokens` 1. The same is `ModelService.WarmUpAsync(ChatRequest)` in .NET.

With several `slots` each slot is a session with its own context: a request runs on the idle session that holds most of its prompt, so
the request after a warm-up finds the prefix whichever slot computed it, as long as that session is idle and no other request has replaced
its context since (a session holds one context; a second conversation with another prefix on the same session replaces it). A repeated
warm-up of a prefix a session still holds computes nothing (`cached_tokens` = `prompt_tokens`, #2320). A session keeps the
start of its context that the new prompt shares and drops the rest (#2345): the next turn skips everything before it, the same prompt
again (regenerate) everything but its last token, and another conversation with the same system message that message, also when the
session holds another conversation's answer. Models with recurrent state (Mamba, RWKV, gated delta nets) cannot drop rows: there the
prompt must continue the session's whole context, else it is computed from its start. Models with sliding-window layers (Gemma) keep
window-sized caches, so dropping more than about one pass of rows (`batch_tokens`) starts over too (docs/kv-cache.md section 1). A
prefix cache shared by requests is part of Sharplight Server's engine.

A chat request or warm-up that fails because the device was lost (or that is submitted after the loss) returns
`SHARPLIGHT_ERROR_DEVICE_LOST` (#691; .NET: `DeviceLostException`); other generation failures return `SHARPLIGHT_ERROR_INTERNAL` with
the engine's message.

Measured by the smoke test (Qwen3-0.6B Q8_0 on the CPU, Ryzen 9 9950X): the warm-up prefills 98 tokens in 60 ms, a second one finds 97 of
them cached (17 ms); the following chat request (115 prompt tokens) takes 98 from the cache and prefills in 34 ms.

Smoke test on the Mac mini (M6, CPU, 2026-12-04, #1492): Qwen2.5-0.5B-Instruct Q4_K_M makes a forced `get_weather` call
(`{"city": "Vienna"}`, 20 tokens, 0.55 s) and answers from the tool result in text; a stop string cuts the greedy answer after two
tokens; the pre-#1492 request layout gives the same answer as the current one. tiny-random-gemma3-vl with its mmproj takes a PNG part,
tiny-random-qwen2_5-omni (converted to `.slm`) jfk.wav as WAV bytes and as samples (303 vs 26 prompt tokens without it).

## Transcription

A speech recognition model (Whisper, Parakeet, Canary, Moonshine, ... as GGUF: transcribe.cpp's and whisper.cpp's files; or `.slm`) is a
model created with `task = "speech-recognition"` and loaded like any other (`context_length`, `slots`, `kv_type` and `kv_tokens` do not
apply). It answers no chat request (`MODEL_UNSUPPORTED`), and a chat model transcribes nothing.

`sharplight_model_transcribe` (#982) transcribes a whole recording and blocks until the text is complete (.NET's
`ISpeechRecognizer.TranscribeAsync`, the same as `POST /v1/audio/transcriptions`):

```c
sharplight_transcription_options options = SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT; /* or NULL for the defaults */
options.language = "en";                                                            /* NULL = detected */
sharplight_transcription_result *result;
sharplight_model_transcribe(model, samples, frames, 44100, 2, &options, &result, &error); /* interleaved floats, any rate */
printf("%s\n", result->text);
for (size_t i = 0; i < result->segment_count; i++) {
    const sharplight_transcription_segment *segment = sharplight_transcription_segment_at(result, i);
    printf("[%.0f-%.0f ms] %s\n", segment->start_ms, segment->end_ms, segment->text);
}
sharplight_free(result); /* one allocation with its segments and strings */
```

- **Audio**: `frames` frames of `channels` interleaved samples (-1..1) at `sample_rate` Hz (1000..768000, 1..64 channels; copied and
  converted to the model's rate). An empty recording is `INVALID_ARGUMENT`. Recordings longer than the model's window are
  windowed as in .NET (docs/model-support.md section 13).
- **Options**: `language` (ISO 639-1; NULL = detected), `prompt` (words or spelling to prefer, models with prompts), the flag
  `SHARPLIGHT_TRANSCRIBE_TRANSLATE` (into English, e.g. Whisper), `cancellation` (ends it soon with `CANCELLED`, no result).
  Decoding is greedy with segment timestamps.
- **Result**: `text` (the segment texts concatenated), `language` (given or detected first; NULL when unknown), `duration_ms` (the
  recording's length), the segments in time order (`start_ms`, `end_ms`, `text` with its leading space, `language`, `speaker` for
  models that tell speakers apart), `wait_ms` (time spent waiting for other transcriptions of the model) and `total_ms`. Segments lie
  `segment_size` bytes apart: read them through `sharplight_transcription_segment_at`, so that a newer library may grow them.
- **One at a time per model**: a recognizer runs one request at a time. Whole-recording transcriptions of one model from several threads
  run one after the other (`wait_ms`); while a live transcription runs on the model the call fails with `INVALID_STATE` (it may run for
  hours), and a live start while a whole-recording transcription runs fails with `INVALID_STATE` too. Load the model twice for parallel
  work.
- **Unload**: like chat requests, a running transcription holds the model; `sharplight_model_unload` waits up to `drain_ms` for it, then
  cuts it off (`INVALID_STATE`).

Measured by the smoke test on an EPYC 7543 (CPU): whisper-tiny.en Q8_0 transcribes jfk.wav (11 s) in 0.6 s, two segments; two threads
at once take 0.47 s and 0.93 s (the second waited 0.47 s).

## Live transcription

A loaded speech recognition model (see "Transcription") also transcribes audio pushed as it arrives.

```c
sharplight_live_transcription_options options = SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT;
options.on_update = on_update;  /* (user_data, const sharplight_transcript_update *) */
options.language = "en";        /* NULL = detected */
sharplight_live_transcription *live;
sharplight_live_transcription_start(model, &options, &live, &error);
while (microphone_running)      /* any rate and channel count, interleaved floats */
    sharplight_live_transcription_push(live, samples, frames, 48000, 2, &error);
sharplight_live_transcription_finish(live, &error); /* the rest is transcribed, then the handle is released */
```

- **Updates**: `kind` `SHARPLIGHT_TRANSCRIPT_FINAL` is newly confirmed text, appended to the earlier final texts and never changed;
  `SHARPLIGHT_TRANSCRIPT_PARTIAL` is the whole unconfirmed text after the last final text and replaces the previous partial text (it may be
  ""). The transcript so far is the final texts followed by the latest partial text; texts carry the space that separates them from what
  precedes them. `start_ms` / `end_ms` are the text's times from the first pushed sample, `received_ms` the audio received when the update
  was made (the latency is `received_ms - end_ms`), `language` the given or detected language. `SHARPLIGHT_LIVE_NO_PARTIALS` sends final
  texts only; `SHARPLIGHT_TRANSCRIBE_TRANSLATE`, the flag of whole-recording transcriptions, translates into English here too.
- **How**: the same `ISpeechRecognizer.TranscribeLiveAsync` as .NET and the HTTP WebSocket (docs/model-support.md section 13 "Live
  transcription"): streaming models (Kyutai STT) step through the audio; every other recognizer decodes the unconfirmed audio again every
  `update_interval_ms` (default 1000) of new audio and confirms the words `agreement_passes` (default 2) consecutive decodes agree on;
  `max_pending_audio_ms` (default 24000) bounds the unconfirmed audio. Shorter intervals give earlier text and cost more compute.
- **Push** copies the samples and returns at once (microseconds; the audio is converted to the model's rate and decoded on the engine's
  threads). The rate and channel count may change between pushes. Pushes from several threads are accepted, but their order is then
  theirs. Once the transcription failed, was cancelled or its model unloaded, push returns that error.
- **Callbacks** come on an engine thread, one at a time and in order, from the start until `sharplight_live_transcription_finish`
  returns, never after. The transcription waits for the callback: return quickly (copy the text, hand it to your UI thread). It may call
  `sharplight_cancellation_cancel`; a push from it is refused (`INVALID_STATE`).
- **Finish** ends the input, waits until the rest is transcribed (the last updates are final ones) and releases the handle, also when the
  transcription failed. Every successful start needs one. It returns the transcription's error: `CANCELLED` after the options'
  `cancellation` was cancelled (no update comes after the cancel returned), `INVALID_STATE` when the model was unloaded meanwhile, a
  decoding error as for chat requests.
- **One at a time per model**: a second start on the same model fails with `INVALID_STATE` until the first is finished (the HTTP server
  queues such connections instead), as does a start while `sharplight_model_transcribe` runs on the model, and that call fails while a
  live transcription runs. Load the model twice (two handles) for two concurrent streams.
- **Unload / destroy**: `sharplight_model_unload` gives a running live transcription its `drain_ms`, then stops it (its push and finish
  return `INVALID_STATE`). Destroying the engine stops and releases its live transcriptions; their handles become stale.

Measured by the smoke test on the Mac mini (M6, CPU): canary-180m-flash Q8_0 on jfk.wav (11 s) pushed in real time in 100 ms pieces gives
its first final text ("And so") 2 s into the recording, 8 of 10 final texts while the audio still runs and the last 120 ms after the
finish; the transcript has the whole-file transcription's words (one comma less). Pushes took at most 2 ms.

## Speech conversations

A spoken conversation (#1500, `ISpeechConversation`): the user's audio pushed as it arrives, the model's spoken reply and the text it
says coming back, as on the HTTP server's `/v1/audio/conversation` WebSocket.

```c
sharplight_speech_conversation_options options = SHARPLIGHT_SPEECH_CONVERSATION_OPTIONS_INIT;
options.on_audio = on_audio;  /* (user_data, const sharplight_audio_chunk *): the model's voice */
options.on_text = on_text;    /* (user_data, const char *piece, double time_ms): what it says */
sharplight_speech_conversation *conversation;
sharplight_speech_conversation_start(model, &options, &conversation, &error);
while (microphone_running)    /* any rate and channel count, interleaved floats */
    sharplight_speech_conversation_push(conversation, samples, frames, 48000, 2, &error);
sharplight_speech_conversation_finish(conversation, &error); /* the reply is delivered, then the handle is released */
```

- **Models**: a `speech-to-speech` model (Kyutai's Moshi) is full-duplex: it listens and speaks at once on one timeline, every 80 ms of
  input yields 80 ms of model audio (silence included) in chunks of `chunk_frames` codec frames (default 4 = 320 ms), and after the input
  ends it listens to `listen_after_ms` (default 5000; `SHARPLIGHT_CONVERSATION_NO_LISTEN_AFTER` = none) of silence for its reply. A
  loaded chat model that hears recordings and speaks in its own voice (Qwen2.5-Omni, MiniCPM-o with their speech models; see "Chat
  requests", spoken answers) holds a turn-based conversation (`ChatSpeechConversation`): the pushed audio is one user turn, the reply
  starts once the input is finished, its times count from the end of the input. Any other model is `MODEL_UNSUPPORTED`.
- **Sampling**: without `SHARPLIGHT_CONVERSATION_SAMPLING` the model's own settings apply (Moshi: audio temperature 0.8 / top-k 250,
  text 0.7 / top-k 25; chat models answer greedily), with `SHARPLIGHT_CONVERSATION_SEED` reproducibly. With the flag, `audio_*` and
  `text_*` select the codes and the text tokens (temperature 0 = greedy, which full-duplex models answer badly). `voice` picks one of a
  model's voices (Qwen2.5-Omni: `Chelsie`, `Ethan`); one-voice models ignore it.
- **Callbacks** come on an engine thread, one at a time and in order (a chunk's text pieces before its audio), from the start until
  `sharplight_speech_conversation_finish` returns, never after. Return quickly. They may call `sharplight_cancellation_cancel`, not push.
  At least one of `on_text` / `on_audio` is required.
- **Push, finish, one at a time, unload**: as for live transcriptions. Push copies and returns at once; finish ends the input, waits
  for the reply (and the listening time) and releases the handle, returning the conversation's error (`CANCELLED` after the
  cancellation, `INVALID_STATE` when the model was unloaded meanwhile). To stop at once, cancel first, then finish. A model holds one
  conversation at a time (a second start is `INVALID_STATE`); chat requests on a speaking chat model run beside it.
  `sharplight_model_unload` gives a conversation its `drain_ms`, then stops it; destroying the engine stops and releases its conversations.

Measured by the smoke test on fedora-blackwell (Ryzen 9 9950X, CPU): tiny-moshi (random weights, converted to `.slm`) answering jfk.wav
(11 s) pushed in 80 ms pieces: 38 audio chunks, 12 s of reply (the input plus 1 s of listening), 150 text pieces in 4.4 s.
The turn-based form (#1503, same machine, CPU, `SHARPLIGHT_SMOKE_SPEAKING_MODEL`): tiny-random-qwen2_5-omni-speech converted to
`omni.slm` + `omni.speech-generator.slm` (talker) + `omni.speech-decoder.slm` (token2wav), random weights: a spoken answer of 16 tokens
gave 85 audio chunks (81.9 s: the random talker runs to its 4,096-code limit) in 24.3 s; the conversation on jfk.wav 85 audio chunks
(92.9 s of reply) and 1,024 text pieces in 24.7 s. The durations say nothing about a real model; the run checks the paths end to end.

## Tasks

What the engine does, and how a C host reaches it (#1485). `sharplight_model_options.task` takes every task kind of the engine
(`TaskKindClients.ClientTypes`, the names of `ModelKinds`): a model of any kind is created, plan-fitted, prepared, loaded and unloaded
like a chat model. A request function on a model of another task is `MODEL_UNSUPPORTED`; on a model that is not loaded, `INVALID_STATE`.
Embedding kinds are hosted as embedding models and `text-reranking` as a reranker, as in the HTTP server. The native library imports
GGUF and `.slm` only: models of other formats run once converted to `.slm` (`sharplight convert`).

| Task (`task`) | .NET client | C API | State |
| --- | --- | --- | --- |
| `chat` (default) | `ModelService` | `sharplight_model_chat`, `sharplight_model_warm_up` | done (#1492: images / audio parts, tools, stop strings, penalties, logit bias; #1500: video parts, spoken answers via `on_audio`; #1503: voices of `.slm` packages) |
| `speech-recognition` | `ISpeechRecognizer` | `sharplight_model_transcribe`, `sharplight_live_transcription_*` | done |
| `text-embedding` | `ITextEmbedder` | `sharplight_model_embed` | done |
| `text-reranking` | `ITextReranker` | `sharplight_model_rerank` | done |
| `text-classification` | `ITextClassifier` | `sharplight_model_classify_text` | done |
| `speech-synthesis` | `ISpeechSynthesizer` | `sharplight_model_synthesize_speech` | done; voices / languages: `sharplight_model_get_task_info` (#1494) |
| `image-classification`, `image-embedding`, `object-detection`, `depth-estimation`, `image-segmentation`, `image-segmentation-semantic`, `ocr`, `image-upscaling` | `IImageClassifier`, `IImageEmbedder`, `IObjectDetector`, `IDepthEstimator`, `IPromptableSegmenter`, `ISemanticSegmenter`, `ITextRecognizer`, `IImageUpscaler` | `sharplight_model_classify_image` (also zero-shot with candidates), `sharplight_model_embed_images`, `sharplight_model_embed_image_texts`, `sharplight_model_detect_objects`, `sharplight_model_estimate_depth`, `sharplight_model_segment_image`, `sharplight_model_segment_semantic`, `sharplight_model_recognize_text`, `sharplight_model_upscale_image` ("Vision") | done; encoded-image handle for interactive segmentation (`sharplight_model_encode_image`, `sharplight_segmentation_image_*`, #1499) |
| `image-generation`, `video-generation`, `video-enhancement`, `3d-generation` | `IImageGenerator`, `IVideoGenerator`, `IVideoEnhancer`, `IMeshGenerator` | `sharplight_model_generate_image`, `sharplight_model_generate_video`, `sharplight_model_enhance_video`, `sharplight_model_generate_mesh` (+ `_get_*_info`) | done (#1488) |
| `voice-activity`, `spoken-language-identification`, `audio-embedding`, `audio-separation`, `audio-codec`, `music-generation`, `audio-generation` | `IVoiceActivityDetector`, `ISpokenLanguageIdentifier`, `IAudioEmbedder`, `IAudioSeparator`, `IAudioCodec`, `IMusicGenerator`, `IAudioGenerator` | `sharplight_model_detect_voice`, `_identify_language`, `_embed_audio`, `_embed_audio_text`, `_classify_audio`, `_separate_audio`, `_encode_audio`, `_decode_audio`, `_generate_music`, `_generate_audio` ("Audio tasks") | done; one request at a time per model |
| `multi-vector-embedding` | `IMultiVectorEmbedder` | `sharplight_model_embed_multi_vector` | done |
| `sparse-embedding` | `ISparseEmbedder` | `sharplight_model_embed_sparse` | done |
| `zero-shot-classification` | `IZeroShotTextClassifier` | `sharplight_model_classify_zero_shot` | done |
| `token-classification` | `ITokenClassifier` | `sharplight_model_classify_tokens` | done |
| `entity-extraction` | `IEntityExtractor` | `sharplight_model_extract_entities` | done |
| `span-scoring` | `ISpanScorer` | `sharplight_model_score_spans` (with images: #1497), `sharplight_model_decide` (typed decisions, #1497) | done |
| `time-series` | `ITimeSeriesForecaster` | `sharplight_model_forecast` | done |
| `speech-to-speech` | `ISpeechConversation` | `sharplight_speech_conversation_*` (also on speaking chat models) | done (#1500) |

All task functions block until their result is complete, hold the model for the call (an unload waits `drain_ms` for it, then cuts
it off with `INVALID_STATE`), may be called from any number of threads at once (as the HTTP server calls the clients), take a
`cancellation` in their options (`CANCELLED`, no result) and return one allocation released with one `sharplight_free`. Arrays of
structs lie `*_size` bytes apart: read them through the header's `_at()` helpers.

### Task info

`sharplight_model_get_task_info` (#1494) tells what a loaded model offers for its task, as the .NET clients' properties do, in one
`sharplight_task_info` allocation: the task it was created with (`"chat"` for a chat model, which gives nothing else), the model's display
name and architecture, and the fields that apply to the task (the others are 0 / NULL with count 0):

| Field | Filled for (.NET property) |
| --- | --- |
| `voices` | speech synthesis (`ISpeechSynthesizer.Voices`: the names for `sharplight_speech_options.voice`), voiced audio codecs |
| `languages` | speech synthesis (`SupportedLanguages`), speech recognition (`ISpeechRecognizer.SupportedLanguages`; flags `SHARPLIGHT_TASK_INFO_DETECTS_LANGUAGE` = `CanDetectLanguage`, `SHARPLIGHT_TASK_INFO_REQUIRES_LANGUAGE` = `RequiresLanguage`, `SHARPLIGHT_TASK_INFO_TRANSLATES` = `CanTranslate`: `SHARPLIGHT_TRANSCRIBE_TRANSLATE` works) |
| `labels` | text / token / image classification and object detection (`Labels`), semantic segmentation (`ClassNames`), audio separation (`Stems`) |
| `prompt_names`, `prompts` | text embedding (`ITextEmbedder.Prompts`: the names for `sharplight_embedding_options.prompt` and the text each prepends) |
| `dimensions` | text / image / audio / multi-vector embedding (`Dimensions`), sparse embedding (`VocabularySize`) |
| `max_sequence_length` | text tasks (`MaxSequenceLength`; multi-vector embedding: `DocumentLength`; span scoring: `MaxPromptTokens`) |
| `flags` | `SHARPLIGHT_TASK_INFO_SCORES_IMAGES`: span scoring with images (`ISpanScorer.SupportsImages`, #1497) |
| `sample_rate`, `channels` | speech and audio tasks (`SampleRate`, `Channels`) |
| `guidance_scales` | speech synthesis (`GuidanceScales`) |

A model that is not loaded is `INVALID_STATE`.

## Generation progress

The generation functions below (#1488) take an optional `on_progress` callback (`sharplight_generation_callback`) in their options.
It is called on the thread that called the function, one call at a time, never after the function returned, and may cancel the call
(`sharplight_cancellation_cancel`). Each `sharplight_generation_progress` has a `phase` (`SHARPLIGHT_GENERATION_DENOISING`,
`_CONDITIONING`, `_DECODING`, `_ENCODING`, `_RESTORING`, or `_WORKING` for 3D generation, which reports only a `fraction`), `step` of
`total_steps` and `fraction` (0..1, of the phase). With `preview_interval` > 0 (image and video generation) some reports carry RGB8
previews: `preview_count` images (a video preview has several frames) read through `sharplight_generation_preview_at()`, valid during
the callback only. Without `on_progress` the functions run the non-streaming client calls (`GenerateAsync` / `EnhanceAsync`).

All of them hold the model for the call like the other task functions, may be called from several threads, but run one generation
per model at a time (the others wait, as the HTTP server gates its image endpoints). Input images are `sharplight_image` (see
"Images"), copied during the call; output images are RGB8 `sharplight_image` entries of the result (tightly packed, `stride` =
`width * 3`), read through the result's `_at()` helper. Inputs the loaded model cannot use (reference images, controls, the tiny
autoencoder, a first frame for a text-only video model, ...) are `INVALID_ARGUMENT` rather than ignored; the `_get_*_info` queries
tell what the model supports.

## Image generation

`task = "image-generation"` (Stable Diffusion 1.x / 2.x, SDXL (+ refiner), SD3, FLUX.1 / FLUX.2, Z-Image, Qwen-Image, ... as `.slm`
or a diffusion GGUF) generates images from a prompt (`IImageGenerator`, `POST /v1/images/generations` and `/v1/images/edits`):

```c
sharplight_image_generation_options options = SHARPLIGHT_IMAGE_GENERATION_OPTIONS_INIT; /* or NULL: the model's defaults */
options.width = 768;
options.height = 512;
options.steps = 20;
options.count = 2;
options.flags = SHARPLIGHT_GENERATE_SEED;
options.seed = 42;
options.on_progress = show_step;   /* optional: (user_data, const sharplight_generation_progress *) per step */
options.preview_interval = 5;      /* optional: a preview every 5 steps */
sharplight_image_generation_result *result;
sharplight_model_generate_image(model, "a lighthouse at dusk, oil painting", &options, &result, &error);
const sharplight_image *second = sharplight_generated_image_at(result, 1); /* RGB8; image i used seed + i */
sharplight_free(result);
```

- **Options** (0 / NULL = the model's default): `negative_prompt`, `width` / `height`, `steps`, `count` (1..64), `guidance_scale`,
  `sampler` (e.g. `"euler"`, `"dpm++"`), `seed` with `SHARPLIGHT_GENERATE_SEED` (the result's `seed` reproduces a run),
  `SHARPLIGHT_GENERATE_TINY_AUTOENCODER` (TAESD decode).
- **Image inputs**: `image` + `strength` (image-to-image, 0..1, 0 = 0.75), `image` + `mask` (inpainting: white = regenerate; GRAY8 or
  the first channel of a colour image, the size of `image`), `image` + `image_guidance_scale` (instruction editing models),
  `reference_images` (editing models; at most `max_reference_images`), `controls` (`sharplight_image_control`: ControlNet condition
  image, `scale`, `start` / `end`, union ControlNets' `mode` + 1, `encoding` (`SHARPLIGHT_CONTROL_ENCODING_HALF_BYTE_RANGE` for
  stabilityai/stable-diffusion-3.5-large-controlnet-canny, `ControlCondition.Encoding`); an inpainting ControlNet takes the request's `image` when its `image`
  is NULL). SDXL refiners: `aesthetic_score`, `negative_aesthetic_score`, `refiner_start`.
- **Info**: `sharplight_model_get_image_generation_info` gives the defaults (size, steps, guidance, sampler, image guidance, aesthetic
  score) and capabilities (`SHARPLIGHT_IMAGE_GENERATION_*` flags — `SHARPLIGHT_IMAGE_GENERATION_CONTROL_ENCODING`: the ControlNet takes `encoding` —, `max_reference_images`, `control_nets`, `control_modes`, `size_multiple`: what `width` / `height` must be a multiple of, 0 = not known; added in #2302, so read it only when `struct_size` covers it), the same as
  the server's `image_generation` model info.
- Not exposed: explicit initial noise (`ImageGenerationOptions.InitialNoise`, for reproducing other implementations).

## Video generation

`task = "video-generation"` (CogVideoX, Wan 2.1 / 2.2, LTX-Video, Mochi, HunyuanVideo, ...) generates a clip
(`IVideoGenerator`): `sharplight_model_generate_video(model, prompt, options, &result, &error)`. Options: `negative_prompt` (NULL =
the model's default), `width` / `height` (multiples of the info's `size_multiple`), `frames` (1 + a multiple of `frame_step`),
`frames_per_second`, `steps`, `guidance_scale`, `guidance_scale_2` (Wan 2.2 A14B's low-noise expert), `sampler`, `seed`,
`SHARPLIGHT_VIDEO_DYNAMIC_GUIDANCE` / `_NO_DYNAMIC_GUIDANCE` and `SHARPLIGHT_VIDEO_TILED_DECODE` / `_NO_TILED_DECODE` (neither = the
model's choice), `image` (first frame: image-to-video) and `last_image` where the info's flags allow them. Progress comes in the
conditioning, denoising and decoding phases; previews are decoded clips (several frames).

The result (`sharplight_video_result`, shared with video enhancement) holds `frame_count` RGB8 frames (`sharplight_video_frame_at()`),
`frames_per_second`, `seed` and, for models that make sound (LTX-2), the audio track (`audio_samples`, `audio_frames`,
`audio_sample_rate`, `audio_channels`; NULL otherwise). Encoding the frames into a file is the host's job (the native library has no
video encoder). `sharplight_model_get_video_generation_info` gives the defaults (size, frames, rate, steps, guidance, sampler,
negative prompt) and `SHARPLIGHT_VIDEO_GENERATION_*` flags.

## Video enhancement

`task = "video-enhancement"` (SeedVR2, ...) restores and upscales frames (`IVideoEnhancer`):
`sharplight_model_enhance_video(model, frames, frame_count, options, &result, &error)` takes an array of `sharplight_image` (any
`SHARPLIGHT_PIXEL_*` format, all of one size; one frame enhances a still image) and returns a `sharplight_video_result`. Options:
`width` / `height` (one of them keeps the aspect ratio; neither = the input size times `scale`), `scale`, `frames_per_batch`,
`color_correction` (`SHARPLIGHT_COLOR_CORRECTION_*`), `frames_per_second` (passed through; 0 = 24), `seed`. Progress phases: encoding,
restoring, decoding. `sharplight_model_get_video_enhancement_info` gives the default scale, batch and colour correction and the size /
frame multiples.

## 3D generation

`task = "3d-generation"` (TripoSR, Hunyuan3D, TRELLIS, multi-view reconstruction models, ...) turns photos (or a prompt, for
text-to-3D models) into a mesh (`IMeshGenerator`):

```c
sharplight_mesh_view view = SHARPLIGHT_MESH_VIEW_INIT;
view.image = &photo;                 /* RGBA8 / BGRA8: its alpha is the object's mask, else the model removes the background */
sharplight_mesh_generation_options options = SHARPLIGHT_MESH_GENERATION_OPTIONS_INIT;
options.flags = SHARPLIGHT_MESH_GLB; /* also return the mesh as a .glb file */
sharplight_mesh_result *mesh;
sharplight_model_generate_mesh(model, &view, 1, &options, &mesh, &error);
/* mesh->positions: vertex_count * 3 floats; mesh->indices: triangle_count * 3; mesh->colors: r, g, b per vertex or NULL */
fwrite(mesh->glb, 1, mesh->glb_size, file);
sharplight_free(mesh);
```

- **Views**: `image`, an optional `foreground` mask (GRAY8, or the alpha of RGBA8 / BGRA8; the size of `image`), `side`
  (`SHARPLIGHT_SIDE_*`, multi-view models); at most the info's `max_images`.
- **Options**: `prompt`, `resolution` (marching-cubes grid), `SHARPLIGHT_MESH_REMOVE_BACKGROUND` / `_KEEP_BACKGROUND`,
  `foreground_ratio`, and for diffusion models (`SHARPLIGHT_MESH_GENERATION_DIFFUSION`) `steps`, `guidance_scale`, `seed`.
- **Result**: positions, normals (when the model gives them), colours, indices (NULL for a point cloud:
  `SHARPLIGHT_MESH_GENERATION_POINT_CLOUD`), and with `SHARPLIGHT_MESH_GLB` the binary glTF (`MeshFiles.WriteGlb`); `options.output`
  places these arrays in host memory ("Output buffers"). Progress reports
  are `SHARPLIGHT_GENERATION_WORKING` with a `fraction`; the client reports on any thread, the API passes them on on the calling
  thread.
- Not exposed: tracking queries and scene reconstruction options (`ISceneReconstructor`, a task of its own).

Measured by the smoke test on fedora-blackwell (Ryzen 9 9950X, CPU, 2026-12-04): tiny-random FLUX.1-schnell (`.slm`, 46 MiB) makes two
64 x 64 images in 2 steps with previews in 78 ms; tiny-random Wan 2.1 T2V makes 5 frames of 64 x 64 in 108 ms; TripoSR (`.slm`, 1.6
GiB) makes a 3,418-vertex, 6,832-triangle coloured mesh plus glb from a 256 x 256 RGBA photo at resolution 64 in 2.5 s.

## Embeddings

A model created with `task = "text-embedding"` (BERT-likes, Qwen3-Embedding, EmbeddingGemma, ... as GGUF or `.slm`; a decoder GGUF
embeds with last-token pooling) embeds texts (`ITextEmbedder.EmbedAsync`, the same as `POST /v1/embeddings`):

```c
const char *texts[] = {"The cat sat on the mat.", "Stock markets fell."};
sharplight_embedding_options options = SHARPLIGHT_EMBEDDING_OPTIONS_INIT; /* or NULL */
options.flags = SHARPLIGHT_EMBED_QUERY;                                    /* the model's "query" prompt, if it has one */
sharplight_embedding_result *result;
sharplight_model_embed(model, texts, 2, &options, &result, &error);
const float *second = result->embeddings + 1 * result->dimensions;        /* row-major, one row per text */
sharplight_free(result);
```

- **Options**: `SHARPLIGHT_EMBED_QUERY` / `SHARPLIGHT_EMBED_DOCUMENT` (the model's query / document prompt; not both), `prompt` (a
  prompt name of the model, which wins over the flags), `dimensions` (Matryoshka truncation, re-normalized; more than the model has is
  `INVALID_ARGUMENT`), `SHARPLIGHT_EMBED_NO_TRUNCATE` (a too-long text is an error instead of being cut).
- **Result**: `count` × `dimensions` floats, `token_counts` per text, `total_tokens`, `total_ms`. The texts of one call are batched.

## Reranking

`task = "text-reranking"` (cross-encoders, Qwen3-Reranker; a decoder GGUF scores yes/no) scores documents against a query
(`ITextReranker.RerankAsync`, `POST /v1/rerank`): `sharplight_model_rerank(model, query, documents, count, options, &result, &error)`.
The result has one `scores` entry (0..1, after the model's sigmoid), `logits` entry and `token_counts` entry per document, in the
documents' order (not sorted). Options: `instruction` (instruction-following rerankers), `SHARPLIGHT_RERANK_NO_TRUNCATE`.

## Text classification

`task = "text-classification"` (sentiment, topic, NLI, ... sequence classifiers) classifies texts (`ITextClassifier`):
`sharplight_model_classify_text(model, texts, pairs, count, options, &result, &error)`. `pairs` (NULL or `count` strings) makes
`texts[i]` and `pairs[i]` one input (sentence-pair models). Each text's labels come best first, `top_k` of them (0 = all):

```c
for (size_t i = 0; i < result->text_count; i++) {
    const sharplight_text_classification *text = sharplight_classification_at(result, i);
    const sharplight_label_score *top = sharplight_label_at(text, 0);
    printf("%s %.3f\n", top->label, top->score);
}
```

## Speech synthesis

`task = "speech-synthesis"` (Qwen3-TTS GGUF with its gen projector as `projector`, or a `.slm` of any TTS family) speaks a text
(`ISpeechSynthesizer`, `POST /v1/audio/speech`):

```c
sharplight_speech_options options = SHARPLIGHT_SPEECH_OPTIONS_INIT; /* or NULL */
options.voice = "ryan";               /* NULL = the model's default voice */
options.on_audio = play_piece;        /* optional: (user_data, const sharplight_audio_chunk *) as the audio is generated */
sharplight_speech_result *result;
sharplight_model_synthesize_speech(model, "Hello there.", &options, &result, &error);
/* result->samples: result->frames frames of result->channels floats at result->sample_rate Hz */
sharplight_free(result);
```

- **Options**: `voice` (a voice name of the model) or a reference recording to clone (`voice_samples` / `voice_frames` /
  `voice_sample_rate` / `voice_channels`, optional `voice_text`: what is said in it; not both), `language`, `instructions` (models that
  take them), `speed` (0.25..4, 0 = 1), `seed` with `SHARPLIGHT_SPEECH_SEED`.
- **Streaming**: with `on_audio` the pieces come on the calling thread as they are generated (`SynthesizeStreamingAsync`), one call at a
  time, never after the function returned; `start_ms` is each piece's offset. The result still holds the whole audio (the pieces
  concatenated); its `voice` is NULL then.

Measured by the smoke test on the Mac mini (M6, CPU, 2026-12-04): Qwen3-0.6B Q8_0 as `text-embedding` embeds three sentences (22
tokens, 1024 dimensions) in 25 ms (cosine of the two cat sentences 0.94, cat vs stocks 0.70); as `text-reranking` it scores two
documents in 129 ms (0.999 vs 0.794); Qwen3-TTS 0.6B CustomVoice f32 speaks a 3 s sentence in 6.2 s (voice aiden), streamed in 2 pieces.

## Multi-vector and sparse embeddings

`task = "multi-vector-embedding"` (ColBERT: answerai-colbert-small, colbertv2.0, GTE-ModernColBERT as `.slm`) embeds each text as one
vector per token (`IMultiVectorEmbedder`); `task = "sparse-embedding"` (SPLADE) as (vocabulary id, weight) pairs (`ISparseEmbedder`).
Both take `SHARPLIGHT_EMBED_QUERY` / `SHARPLIGHT_EMBED_DOCUMENT` (ColBERT: query / document markers and lengths) and
`SHARPLIGHT_EMBED_NO_TRUNCATE` in their own options struct; the sparse one also `max_entries` (the n largest weights per text). Both
results put every text's rows into one array, with `count + 1` offsets:

```c
sharplight_multi_vector_result *mv;
sharplight_model_embed_multi_vector(colbert, texts, 2, NULL, &mv, &error);
for (size_t row = mv->offsets[1]; row < mv->offsets[2]; row++) {     /* the rows of text 1 */
    const float *vector = mv->vectors + row * mv->dimensions;         /* token id: mv->token_ids[row] (-1 when unknown) */
}
sharplight_sparse_embedding_result *sp;
sharplight_model_embed_sparse(splade, texts, 2, NULL, &sp, &error);
for (size_t k = sp->offsets[0]; k < sp->offsets[1]; k++) {           /* text 0; indices ascending */
    printf("%d %.3f\n", sp->indices[k], sp->weights[k]);
}
```

Score a query against a document with MaxSim (ColBERT: per query row the best dot product with any document row, summed) or the dot
product over shared indices (SPLADE).

## Zero-shot classification

`task = "zero-shot-classification"` (an NLI model: DeBERTa-v3 MNLI, BART-MNLI) classifies texts into labels of the caller's choosing
(`IZeroShotTextClassifier`): `sharplight_model_classify_zero_shot(model, texts, count, labels, label_count, options, &result, &error)`.
The result is a `sharplight_classification_result` as from `sharplight_model_classify_text`: per text every candidate label, best
first, `index` its position in `labels`. Options: `hypothesis_template` (`"{}"` stands for the label; default `"This example is {}."`),
`SHARPLIGHT_ZERO_SHOT_MULTI_LABEL` (each label on its own: entailment vs contradiction, instead of a softmax over the labels),
`SHARPLIGHT_ZERO_SHOT_NO_TRUNCATE`.

## Entities

Token classification and entity extraction share one result: per text a list of `sharplight_entity` (label, score, covered `text`, and
`start` / `end` as **UTF-8 byte offsets** into the input, so `memcmp(input + e->start, e->text, e->end - e->start) == 0`):

```c
for (size_t i = 0; i < result->text_count; i++) {
    const sharplight_text_entities *text = sharplight_entities_at(result, i);
    for (size_t j = 0; j < text->entity_count; j++) {
        const sharplight_entity *e = sharplight_entity_at(text, j);
        printf("%.*s %s %.2f\n", (int)(e->end - e->start), texts[i] + e->start, e->label, e->score);
    }
}
```

- **Token classification**: `task = "token-classification"` (NER / POS BERT-likes; `ITokenClassifier`):
  `sharplight_model_classify_tokens(model, texts, count, options, &result, &error)`. `aggregation` merges tokens into entities as
  transformers' pipeline does (`SHARPLIGHT_AGGREGATION_SIMPLE` by default; `_NONE` gives one entry per token with its tag and
  `token_index`; `_FIRST` / `_AVERAGE` / `_MAX` decide per word). `ignore_labels` leaves labels out (NULL = `"O"`; non-NULL with
  `ignore_label_count` 0 keeps everything).
- **Entity extraction**: `task = "entity-extraction"` (GLiNER, uni- and bi-encoder; `IEntityExtractor`) finds entities of types the
  caller names: `sharplight_model_extract_entities(model, texts, count, labels, label_count, options, &result, &error)`. `threshold`
  (default 0.5), `SHARPLIGHT_ENTITIES_NESTED` (spans inside kept spans allowed), `SHARPLIGHT_ENTITIES_MULTI_LABEL`. `token_index` is -1
  (spans are words). More types than the model takes at once is `INVALID_ARGUMENT`.

## Span scoring

`task = "span-scoring"` (decision models: Clef, vLLM Decision 2.0; `ISpanScorer`) scores the options of a prompt that holds questions
and their options in one forward pass, like `POST /v1/score_spans`. The prompt is a list of `sharplight_prompt_segment`s in the model's
prompt format, each tokenized on its own; `role` marks question and option spans (an option belongs to the last question before it, or
to the first one after it when it comes first, as in Decision 2.0's format) and `kind` the question's kind (choice, binary, score):

```c
sharplight_prompt_segment prompt[] = {
    {"Context:\nThe app crashes on start.\n\nQuestion:\nWhich team?\nOptions:", SHARPLIGHT_SEGMENT_TEXT, 0},
    {"\n<option>\n", SHARPLIGHT_SEGMENT_TEXT, 0}, {"mobile\n</option>", SHARPLIGHT_SEGMENT_OPTION, 0},
    {"\n<option>\n", SHARPLIGHT_SEGMENT_TEXT, 0}, {"billing\n</option>", SHARPLIGHT_SEGMENT_OPTION, 0},
    {"\n\nDecision:", SHARPLIGHT_SEGMENT_QUESTION, SHARPLIGHT_QUESTION_CHOICE}};
sharplight_span_scoring_result *result;
sharplight_model_score_spans(model, prompt, 6, NULL, &result, &error);
int best = result->best_options[0];          /* index into scores / probabilities / option_questions */
```

The result holds per option its raw `scores`, `probabilities` (softmax over the options of its question) and `option_questions`, per
question `best_options`, and the prompt's `token_count`. `SHARPLIGHT_SPANS_NO_SPECIAL_TOKENS` keeps special-token text plain.

Prompts with images (#1497, `ScoreWithImagesAsync`): models whose task info has `SHARPLIGHT_TASK_INFO_SCORES_IMAGES` (Clef-Flash loaded
with its vision tower) take `options.images` / `image_count` (`sharplight_image`, any pixel format, at most 8). A
`SHARPLIGHT_SEGMENT_MEDIA` segment writes the model's image markers (Clef: `<|vision_start|><|image_pad|><|vision_end|>` per image; its
special-token text is always parsed), and each image placeholder takes the next image; the image rows count in `token_count`. Placeholders
and images must match in number (`INVALID_ARGUMENT`); images on a model without a tower are `MODEL_UNSUPPORTED`.

```c
sharplight_prompt_segment prompt[] = {
    {"State: ", SHARPLIGHT_SEGMENT_TEXT, 0},
    {"<|vision_start|><|image_pad|><|vision_end|>", SHARPLIGHT_SEGMENT_MEDIA, 0},
    {"\nWhat is in the picture?", SHARPLIGHT_SEGMENT_QUESTION, SHARPLIGHT_QUESTION_CHOICE},
    {" a cat", SHARPLIGHT_SEGMENT_OPTION, 0}, {" a dog", SHARPLIGHT_SEGMENT_OPTION, 0}};
sharplight_span_scoring_options options = SHARPLIGHT_SPAN_SCORING_OPTIONS_INIT;
options.images = &photo;                     /* a sharplight_image */
options.image_count = 1;
sharplight_model_score_spans(model, prompt, 5, &options, &result, &error);
```

### Typed decisions

`sharplight_model_decide(model, state, questions, count, options, &result, &error)` (#1497; `SpanScorerDecisions.DecideAsync`, what the
server serves at `POST /v1/systemone`) takes the questions as data and writes the prompts itself, in the model's format (from its span head
type: Clef answers every question in one forward pass, Decision 2.0 one per question; `options.format` forces one), then calibrates the
probabilities with the model's temperatures and score biases. A question has an `id`, a `kind` (`SHARPLIGHT_QUESTION_CHOICE`: options with
unique keys; `_SCORE`: 2 to 10 levels, lowest first, keys ignored; `_BINARY`: optional descriptions of `"true"` / `"false"`), its
`instructions` and the options' descriptions. Values are plain text, or JSON text (an object, an array, a `"string"`, as in a
`/v1/systemone` request) with `SHARPLIGHT_DECISION_JSON`. Images of the state go in `options.images` (Clef with its tower only).

```c
sharplight_decision_option teams[] = {{"mobile", "The iOS and Android apps"}, {"billing", "Invoices and payments"}};
sharplight_decision_option levels[] = {{NULL, "not urgent"}, {NULL, "soon"}, {NULL, "now"}};
sharplight_decision_question questions[] = {
    {"team", SHARPLIGHT_QUESTION_CHOICE, 0, "Which team owns the ticket?", teams, 2},
    {"urgency", SHARPLIGHT_QUESTION_SCORE, 0, "How urgent is it?", levels, 3}};
sharplight_decision_result *result;
sharplight_model_decide(model, "Ticket: the app crashes on start.", questions, 2, NULL, &result, &error);
const sharplight_decision_answer *team = sharplight_decision_answer_at(result, 0);   /* team->choice, team->confidence */
const sharplight_decision_answer *urgency = sharplight_decision_answer_at(result, 1); /* urgency->score: the expected level */
sharplight_free(result);
```

Each answer (in question order) has its `id` and `kind`, `option_keys` / `probabilities` in the model's option order (Clef sorts a choice
by key; score keys are `"0"`, `"1"`, ...), and by kind: a choice its `choice` and `confidence`, a score the expected level `score` and
`confidence`, a yes/no question `probability_true`; values that do not apply are `NAN` (`choice` NULL). `input_tokens` counts every prompt.
An invalid request is `INVALID_ARGUMENT` with the question named (`questions.<id>: ...`, the server's rules); a model without a known
decision format, or images the format or model cannot take, is `MODEL_UNSUPPORTED`.

Smoke measurements (#1497, CPU, RTX 5090 container's EPYC 7543): the tiny Decision 2.0 GGUF answers three questions (three prompts,
266 tokens) in 5 ms; tiny-random-clef-vl as `.slm` scores a prompt with one 64 x 48 image (45 tokens against 13 without the image) in 17 ms
and answers three questions about two images in one 372-token pass in 10 ms.

## Time series

`task = "time-series"` (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai as `.slm`; `ITimeSeriesForecaster`) forecasts series:
`sharplight_model_forecast(model, series, count, options, &result, &error)`. A `sharplight_series` is `length` floats at a regular
interval, oldest first (`NAN` = missing). The series are independent by default (they need not be aligned; batched per model pass where
the model can, as `ForecastSeriesBatchAsync`); `SHARPLIGHT_FORECAST_JOINT` or `covariates` make them the targets of one multivariate
forecast (aligned, models with joint forecasting such as Chronos-2 and Moirai, else `MODEL_UNSUPPORTED`).

```c
float history[96] = {...};
sharplight_series series = {history, 96};
sharplight_forecast_options options = SHARPLIGHT_FORECAST_OPTIONS_INIT;
options.horizon = 24;                         /* 0 = the model's default */
float levels[] = {0.1f, 0.5f, 0.9f};          /* NULL = the model's own */
options.quantile_levels = levels;
options.quantile_level_count = 3;
sharplight_forecast_result *result;
sharplight_model_forecast(model, &series, 1, &options, &result, &error);
const sharplight_forecast *f = sharplight_forecast_at(result, 0);
/* f->mean[t]; quantile q at step t: f->quantiles[q * f->horizon + t], its level f->quantile_levels[q] */
```

Other options: `samples` / `temperature` / `top_k` / `seed` with `SHARPLIGHT_FORECAST_SEED` (sampling models: Chronos T5),
`patch_size` or `SHARPLIGHT_FORECAST_AUTO_PATCH` (Moirai 1.x), `covariates` (`sharplight_covariate`: a name, the history aligned with
the targets and, for known-future covariates, one value per forecast step). The series carry no timestamps or frequency: the models
read the values only.

Measured by the smoke test on fedora-ws (Ryzen 9 7950X, CPU, 2026-12-04; `.slm` converted with `sharplight-convert`):
answerai-colbert-small-v1 embeds three sentences (29 rows of 96) in 217 ms, MaxSim(query, answer) 8.74 vs 7.81 for an unrelated text;
splade-ettin-encoder-17m 48 ms (dot 220 vs 149); DeBERTa-v3-base-mnli-fever-anli picks "sports" (0.997) and "economy" (0.891);
wikineural-multilingual-ner and gliner_small-v2.1 find Angela Merkel, Emmanuel Macron and Paris at the right byte offsets after a
multi-byte "Café" (69 / 33 ms); chronos-bolt-tiny forecasts two series (12 steps, 3 quantiles) in 41 ms.

## Audio tasks

The audio task kinds (#1489) are models created with their task (`sharplight_model_options.task`) and loaded like any other; each answers
only its own functions (`MODEL_UNSUPPORTED` otherwise). Audio input is a whole recording as for `sharplight_model_transcribe`:
`frames` frames of `channels` interleaved floats at `sample_rate` Hz (1000..768000, 1..64 channels; copied, converted to the model's
rate and channels; empty is `INVALID_ARGUMENT`). Audio output is a `sharplight_audio_result` (interleaved floats, `sample_rate`,
`channels`, `frames`, `duration_ms`, `total_ms`, and for generation the `seed` used). Every result is one allocation, released with one
`sharplight_free`; arrays of structs lie `*_size` bytes apart and are read through the `*_at` helpers. These clients run one request at a
time per model: calls from several threads wait for each other (load the model twice for parallel work). `cancellation` stops a request
between steps / segments with `CANCELLED` and no result. Progress (`sharplight_audio_progress`: `step` / `total_steps`, `fraction`,
`elapsed_ms`) and preview audio (`sharplight_audio_chunk`, the speech synthesis callback type) come on the calling thread, one call at a
time, never after the function returned; a callback may cancel.

| Task | Models (as `.slm`) | Functions |
| --- | --- | --- |
| `voice-activity` | Silero VAD | `sharplight_model_detect_voice`, `sharplight_vad_stream_*` (streaming) |
| `spoken-language-identification` | SpeechBrain ECAPA VoxLingua107 | `sharplight_model_identify_language` |
| `audio-embedding` | CLAP | `sharplight_model_embed_audio`, `sharplight_model_embed_audio_text`, `sharplight_model_classify_audio` |
| `audio-separation` | Demucs (htdemucs, _ft, _6s) | `sharplight_model_separate_audio` (progress) |
| `audio-codec` | EnCodec, DAC, Mimi, SNAC | `sharplight_model_encode_audio`, `sharplight_model_decode_audio` |
| `music-generation` | MusicGen (incl. melody, stereo) | `sharplight_model_generate_music` (progress, preview audio) |
| `audio-generation` | Stable Audio Open / 3, ACE-Step | `sharplight_model_generate_audio` (progress per step) |

The native library registers only the GGUF and `.slm` importers: convert Hugging Face / ONNX checkpoints with `sharplight-convert convert`
first (samples/Sharplight.Convert).

```c
/* Voice activity: segments plus the per-frame probabilities. */
sharplight_vad_result *vad;
sharplight_model_detect_voice(vad_model, samples, frames, 48000, 2, NULL, &vad, &error);
for (size_t i = 0; i < vad->segment_count; i++) {
    const sharplight_voice_segment *s = sharplight_voice_segment_at(vad, i);
    printf("speech %.0f-%.0f ms (p %.2f)\n", s->start_ms, s->end_ms, s->probability);
}
sharplight_free(vad);

/* Codec round trip: the encode result is also the decode input. */
sharplight_audio_codes *codes;
sharplight_model_encode_audio(codec, samples, frames, 24000, 1, NULL, &codes, &error);
sharplight_audio_result *audio;
sharplight_model_decode_audio(codec, codes, NULL, &audio, &error);
sharplight_free(codes);
sharplight_free(audio);

/* Music with progress. */
sharplight_music_options music = SHARPLIGHT_MUSIC_OPTIONS_INIT;
music.duration_ms = 8000;
music.on_progress = on_progress; /* (user_data, const sharplight_audio_progress *) */
sharplight_model_generate_music(musicgen, "calm lo-fi piano", &music, &audio, &error);
```

- **Voice activity** (`IVoiceActivityDetector`): `sharplight_vad_options` maps `VoiceActivityDetectionOptions` (`threshold` 0.5,
  `negative_threshold`, `min_speech_ms` 250, `max_speech_ms` unlimited, `min_silence_ms` 100, `speech_pad_ms` 30; 0 = default,
  `SHARPLIGHT_VAD_NO_PAD` for no padding, `SHARPLIGHT_VAD_SPLIT_AT_LAST`). Segments carry `start_ms` / `end_ms`, `start_frame` /
  `end_frame` in frames of the input and the mean `probability` of their frames; the result also holds every frame's probability
  (`frame_ms` apart). The model analyzes the recording once. For audio that arrives in pieces (#2873) create a `sharplight_vad_stream`
  (`sharplight_vad_stream_create(model, sample_rate, &stream, &error)`; mono audio, `sample_rate` 0 = the detector's, other rates are
  resampled on the fly): each `sharplight_vad_stream_push(stream, samples, count, probabilities, capacity, &written, &error)` runs on the
  calling thread and writes the probabilities of the frames it completed (size the buffer with `sharplight_vad_stream_frame_count`;
  a smaller `capacity` is `INVALID_ARGUMENT` and changes nothing), `sharplight_vad_stream_flush` completes the last partial frame with zeros
  (at most 2 probabilities: `capacity` 2 always suffices) and restarts the stream, `sharplight_vad_stream_reset` restarts it at once,
  `sharplight_vad_stream_get_info` gives `frame_ms` / `frame_samples` / the rates, `sharplight_vad_stream_destroy` releases it. The
  probabilities equal those of `sharplight_model_detect_voice` on the same audio whatever the piece sizes. A stream holds no lease on
  the model (an unload invalidates it: `INVALID_STATE`); calls on one stream wait for each other, several streams may run in parallel.
  The host segments the probabilities itself (thresholds, minimum lengths) as it needs.
  The library opens transcribe.cpp's Silero GGUF (`silero-vad-v6.2-F32.gguf`) directly; Silero's ONNX exports and whisper.cpp's
  `ggml-silero-v*.bin` load as `.slm` packages converted with `Sharplight.Convert` (the native library registers the GGUF and `.slm` importers only).
- **Spoken-language identification** (`ISpokenLanguageIdentifier`, #2872): `sharplight_model_identify_language` returns a
  `sharplight_audio_classification_result`, best first: `label` the language (an ISO 639 code of the model, listed in
  `sharplight_task_info.languages`), `score` its probability, `index` its position in that list, `logit` the raw output.
  `sharplight_language_id_options.candidates` restricts the answer to some languages (codes, locales such as `en-US` or English names,
  e.g. a speech recognizer's `languages`): the probabilities are renormalized over them and the labels keep the candidates' spelling, so
  the best one can go straight into `sharplight_transcription_options.language`; none of them known is `INVALID_ARGUMENT`. `top_k`
  0 returns every language. Up to the recording's first 30 s are analyzed.
- **Audio embeddings** (`IAudioEmbedder`): `sharplight_model_embed_audio` returns a `sharplight_embedding_result` with one row (no
  tokens); `sharplight_model_embed_audio_text` embeds captions into the same space (one row per text), so cosine similarity compares them.
  `long_audio` picks what happens beyond the model's clip (`SHARPLIGHT_LONG_AUDIO_FIRST` / `_AVERAGE` / `_FUSION`);
  `SHARPLIGHT_AUDIO_EMBED_NO_NORMALIZE` keeps the raw length. `sharplight_model_classify_audio` is zero-shot tagging against the call's
  labels: `sharplight_audio_classification_result` with `sharplight_label_score`s best first (`index` = position in the call's labels,
  `score` = softmax over them, `logit` = scaled similarity), `top_k` 0 = all.
- **Separation** (`IAudioSeparator`): stems (`name`, audio at the model's rate and channels, as long as the mixture) in the model's
  order; `on_progress` gets the `fraction` after every segment (`step` 0); `SHARPLIGHT_SEPARATION_OVERLAP` sets `overlap` (0..<1, default
  0.25).
- **Codecs** (`IAudioCodec`): `sharplight_audio_codes` holds the codes codebook-major (`codes[codebook * frames + frame]`), the per-chunk
  `scales` of normalizing codecs (EnCodec 48 kHz) and the codec's shape (`sample_rate`, `channels`, `frame_rate`, `codebook_count`,
  `codebook_size`). `codebooks` in the options sets the bit rate of an encode (0 = the codec's default). A decode takes the struct as the
  encode returned it, or one the host filled (`struct_size`, `codebooks`, `frames`, `codes`, optionally `scales`); codes outside
  `[0, codebook_size)` or more codebooks than the codec has are `INVALID_ARGUMENT`.
- **Music generation** (`IMusicGenerator`): `duration_ms` (0 = 10 s or the model's longest when shorter; longer is `INVALID_ARGUMENT`), `guidance_scale`, `temperature`,
  `top_k` (-1 = every code), `top_p`, `SHARPLIGHT_MUSIC_GREEDY`, `SHARPLIGHT_MUSIC_SEED`, and a reference melody (`melody_*`, melody models).
  `on_progress` reports with each streamed update (`step` = code frames generated, a few reports per request); `on_audio` gets preview pieces decoded in windows while it runs (they differ slightly
  from the result at the window borders; the result is decoded at once). With either callback the streaming call runs.
- **Audio generation** (`IAudioGenerator`): `negative_prompt`, `lyrics` + `language` (models that sing), `duration_ms` (as for music), `steps`,
  `guidance_scale`, `shift` and `SHARPLIGHT_AUDIO_GENERATION_SEED`; 0 / NULL = the model's default. `on_progress` reports every denoising
  step. The latent diffusion models produce no previews.

Measured by the smoke test on fedora-ws (Ryzen 9 7950X, CPU) on jfk.wav (11 s): Silero VAD 21 ms (5 segments, 344 frames of 32 ms),
CLAP (htsat-unfused) audio embedding 0.43 s, htdemucs separation 2.5 s (4 stems), EnCodec 24 kHz encode 0.45 s (8 codebooks x 825 frames)
and decode 0.28 s; MusicGen small 2 s of music in 17 s.

## Images

Image arguments and image results are a `sharplight_image` (#1487): `width` × `height` pixels, top row first, `stride` bytes from one
row to the next (0 = tightly packed) and a `format`:

| `format` | Bytes per pixel | Notes |
| --- | --- | --- |
| `SHARPLIGHT_PIXEL_RGB8` (0) | 3 | the default; what every result image is |
| `SHARPLIGHT_PIXEL_RGBA8` | 4 | alpha is ignored on input |
| `SHARPLIGHT_PIXEL_BGRA8` | 4 | Windows / Core Graphics bitmaps; alpha is ignored on input |
| `SHARPLIGHT_PIXEL_GRAY8` | 1 | masks and class maps; a gray input becomes R = G = B |

An argument is copied during the call (convert once to RGB, so the host's buffer is free as soon as the function returns); a crop is
a pointer into a larger image with that image's `stride`. Each side is 1..32768 pixels, 2^28 pixels at most. The library decodes no
files (PNG, JPEG): the host does. Masks in results are `GRAY8` with 255 inside and 0 outside.

## Vision

The vision task kinds (#1487) share one options struct, `sharplight_vision_options` (`SHARPLIGHT_VISION_OPTIONS_INIT`, or NULL for the
defaults); each function reads the fields of its task. Every function blocks until its result is complete, any number of threads may
call them (a model runs one request at a time, later ones wait) and `cancellation` ends a call soon (`CANCELLED`). The functions
translate between the C structs and the .NET clients of `Sharplight.Vision`; the results are those of the clients, unchanged.

| Function | Task (`task`) | Client call | Result |
| --- | --- | --- | --- |
| `sharplight_model_classify_image` | `image-classification` (ViT, ResNet, ConvNeXt, EfficientNet, ...) | `IImageClassifier.ClassifyAsync` | labels best first (`sharplight_label_score`), `top_k` (0 = 5, -1 = all) |
| same, with `candidates` | `image-embedding` with a text side (CLIP, SigLIP) | `IImageEmbedder.ClassifyZeroShotAsync` | the candidates best first; `index` = candidate index |
| `sharplight_model_embed_images` | `image-embedding` (CLIP, SigLIP, DINOv2, ...) | `IImageEmbedder.EmbedImageAsync` per image | a `sharplight_embedding_result` (no tokens); unit length unless `SHARPLIGHT_VISION_NO_NORMALIZE` |
| `sharplight_model_embed_image_texts` | `image-embedding` with a text side | `IImageEmbedder.EmbedTextAsync` | a `sharplight_embedding_result` in the image space; image-only models: `MODEL_UNSUPPORTED` |
| `sharplight_model_detect_objects` | `object-detection` (DETR, RT-DETR, YOLOS, layout detectors) | `IObjectDetector.DetectAsync` | boxes (left, top, width, height in input pixels), label, score, `reading_order`, mask (`GRAY8`) |
| `sharplight_model_estimate_depth` | `depth-estimation` (Depth Anything, DPT) | `IDepthEstimator.EstimateAsync` | `width` × `height` floats with `min` / `max` |
| `sharplight_model_segment_image` | `image-segmentation` (SAM 2) | `IPromptableSegmenter.SegmentAsync` | candidate masks best first, each with predicted IoU and area; `object_score` |
| `sharplight_model_encode_image`, then `sharplight_segmentation_image_segment` per prompt | `image-segmentation` (SAM 2) | `IPromptableSegmenter.EncodeImageAsync`, then `SegmentAsync(SegmentationImage, ...)` | a `sharplight_segmentation_image` handle; per prompt the same result as `sharplight_model_segment_image` |
| `sharplight_model_segment_semantic` | `image-segmentation-semantic` (SegFormer, Mask2Former / OneFormer semantic, BiRefNet / RMBG matting) | `ISemanticSegmenter.SegmentAsync` | class index per pixel, class names, optional logits, matting `alpha` |
| `sharplight_model_recognize_text` | `ocr` (PaddleOCR, TrOCR, Florence-2, GOT-OCR) | `ITextRecognizer.RecognizeAsync` | the text and its regions (text, optional box and confidence) in reading order |
| `sharplight_model_upscale_image` | `image-upscaling` (Real-ESRGAN, SwinIR, Swin2SR) | `IImageUpscaler.UpscaleAsync` | an RGB8 image `scale` times larger |

```c
sharplight_image image = SHARPLIGHT_IMAGE_INIT;
image.width = w;
image.height = h;
image.format = SHARPLIGHT_PIXEL_BGRA8;
image.stride = bytes_per_row;
image.pixels = bitmap;

sharplight_vision_options options = SHARPLIGHT_VISION_OPTIONS_INIT;
options.flags = SHARPLIGHT_VISION_SCORE_THRESHOLD;
options.score_threshold = 0.3f;
sharplight_detection_result *found;
if (sharplight_model_detect_objects(detector, &image, &options, &found, &error) == SHARPLIGHT_OK) {
    for (size_t i = 0; i < found->object_count; i++) {
        const sharplight_detected_object *o = sharplight_detected_object_at(found, i);
        printf("%s %.2f at %.0f,%.0f %.0fx%.0f\n", o->label, o->score, o->x, o->y, o->width, o->height);
    }
    sharplight_free(found);
}
```

- **Options by task**: classification `top_k`; detection `score_threshold` with `SHARPLIGHT_VISION_SCORE_THRESHOLD` (else 0.5),
  `max_detections` (0 = 100, -1 = no limit), `nms_iou` (0 = the model's default), `SHARPLIGHT_VISION_CLASS_AGNOSTIC_NMS`,
  `SHARPLIGHT_VISION_NO_MASKS`; depth and semantic segmentation `SHARPLIGHT_VISION_MODEL_SIZE` (the map at the model's output size instead
  of resized to the image); semantic segmentation `SHARPLIGHT_VISION_LOGITS` (class-major `class_count` × `logits_height` × `logits_width`);
  promptable segmentation `SHARPLIGHT_VISION_SINGLE_MASK`; OCR `mode` (one of the model's modes; an unknown one is `INVALID_ARGUMENT`),
  `input` (the mode's text input) and `max_tokens` (0 = 128); upscaling `tile_size` (0 = 192) and `tile_padding` (0 = 16, -1 = none);
  embeddings `SHARPLIGHT_VISION_NO_NORMALIZE`.
- **Segmentation prompt**: `sharplight_segment_prompt` holds points (`sharplight_segment_point`: x, y, `positive` 1 / 0 for background; a
  fixed 16-byte array element) and / or a box with `SHARPLIGHT_SEGMENT_BOX`, in pixels of the image. `sharplight_model_segment_image` encodes the image on every call.
- **Interactive segmentation** (#1499): `sharplight_model_encode_image(model, &image, options, &encoded, &error)` runs SAM 2's image
  encoder once (only `options.cancellation` is used) and returns a `sharplight_segmentation_image`; each click is then a cheap
  `sharplight_segmentation_image_segment(encoded, &prompt, options, &result, &error)` (the mask decoder only; same result struct,
  `SHARPLIGHT_VISION_SINGLE_MASK` applies). `sharplight_segmentation_image_size()` gives the encoded image's size. The handle holds the
  encoding in host memory, not a lease on the model: unloading (or destroying) the model invalidates it at once — later calls return
  `INVALID_STATE`, encode again after reloading — and never holds the unload up. `sharplight_segmentation_image_destroy()` releases it
  (also an invalidated one; NULL is a no-op); destroying the engine releases the handles left.
- **Arrays** of results (labels, objects, masks, regions) are read through `sharplight_image_label_at()`,
  `sharplight_detected_object_at()`, `sharplight_segment_mask_at()` and `sharplight_text_region_at()`.
Measured by the smoke test on 9031898e6dc8 (EPYC 7543, CPU device, 2026-12-04; `.slm` packages converted from the catalog's
checkpoints with `sharplight-convert convert`, synthetic 160 x 120 picture): ResNet-18 classifies in 12 ms (the BGRA copy with padded
rows gives the same scores); SigLIP base embeds three images in 905 ms and picks the right one of two captions zero-shot (0.77);
RT-DETR R18 detects in 497 ms; Depth Anything V2 small estimates depth in 1.0 s (518 x 518 at the model's size); SAM 2.1 tiny segments
a point prompt in 1.7 s (3 masks); SegFormer b0 labels the picture in 165 ms (150 ADE classes, logits 128 x 128); PP-OCRv5 mobile reads
a rendered two-line text image ("Sharplight OCR", "Hello", "2026", with boxes); Real-ESRGAN x4plus upscales 64 x 48 to 256 x 192 in 638 ms.
Encode once, prompt many times (#1499; fedora-blackwell, Ryzen 9 9950X, CPU device, 2026-12-04, SAM 2.1 tiny converted from
facebook/sam2.1-hiera-tiny, same picture): `sharplight_model_encode_image` 1.2 s, then 107 ms per point prompt with
`sharplight_segmentation_image_segment`; its masks equal those of `sharplight_model_segment_image` bit for bit.

- **Not in the C API yet**: universal (instance / panoptic) segmentation through `IUniversalSegmenter`, the document reader (layout +
  OCR per region), progress of long upscales.

## Adding to the API

1. Declare the function and its structs in `sharplight.h`; structs start with `uint32_t struct_size` and grow at the end only. Names are
   `sharplight_<object>_<verb>` (`sharplight_live_transcription_push`); a query returning a result struct is `sharplight_<object>_get_<what>`
   (`sharplight_model_get_info`). Boolean options are bits of a `flags` field. Padding is an explicit `uint32_t reserved` (0), last, or
   right after `struct_size` when every other field is 8 bytes wide (`sharplight_transcription_segment`); never between other fields.
2. Add the managed struct (same order) and the export in `Exports`, with its body in `Guard`.
3. Put shared logic into Core, Serving or Hosting; the native layer only translates.
4. Extend `tools/c-api-check/smoke.c`. `run.sh` also compares the library's exports with the header (its one-line `static inline`
   helpers, the `_at()` functions, are left out of the comparison automatically).
5. A task request function: `NativeEngine.OnTask<TClient, T>` leases the model and finds its client; results go into one allocation
   through `NativeBlock` (`Exports.Tasks.cs`, `NativeTaskResults`). Update the "Tasks" table. A large result (audio, pixels, embedding
   values, maps) reserves its arrays with `ReserveOutput` and its options end with `const sharplight_output_allocator *output`
   (`NativeOutput.Read`; "Output buffers"). Its result type's comment says who releases it (`check-ownership.py`).
6. A change that breaks existing hosts raises `SHARPLIGHT_ABI_VERSION` and `NativeVersion.Abi` together.
