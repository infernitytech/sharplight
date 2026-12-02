# C API

`src/Sharplight.Native` publishes Sharplight as a NativeAOT shared library with a C header,
[`sharplight.h`](../src/Sharplight.Native/include/sharplight.h), for hosts written in Rust, C, C++ or anything that calls C. No .NET
runtime, JIT, HTTP server or ICU is needed on the target machine (the library is built with `InvariantGlobalization=true`;
tokenization and Unicode normalization give the same results as with ICU, docs/native-aot.md "Globalization (ICU)"). This document is the contract; the header has the functions.

| Part | Contents | State |
| --- | --- | --- |
| 1 (#649) | engine, devices, logging, errors, versions | done |
| 2 (#663) | plan-fit, load with progress and cancel, prepare, state, unload | planned |
| 3 (#664) | chat requests, usage, warm-up, request cancel, streaming | planned |
| 4 (#665) | distribution | planned |

## Build and files

```bash
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out   # osx-arm64, win-x64, ...; no clang: -p:CppCompilerAndLinker=gcc
tools/c-api-check/run.sh                                              # publish, fail on IL warnings, build and run smoke.c
```

| Platform | Library | Next to it |
| --- | --- | --- |
| Linux | `libSharplight.Native.so` | `libslang-compiler.so`, `libslang-glslang.so` |
| macOS | `libSharplight.Native.dylib` (install name `@rpath/...`) | `libslang-compiler.dylib`, `libslang-glslang.dylib` |
| Windows | `Sharplight.Native.dll`, import library `Sharplight.Native.lib` | `slang-compiler.dll`, `slang-glslang.dll` |

Slang compiles the GPU kernels. It is looked up in the folder of the Sharplight library first, wherever the host's executable is.
The library is the composition root: it references the providers (Metal, Vulkan, CPU), the GGUF and `.slm` importers and
`Sharplight.Hosting`, and holds no engine logic of its own. x64 builds need AVX2 ([native-aot.md](native-aot.md)).

Only Linux x64 is built and run in CI so far.

## Versions

- `sharplight_abi_version()` is the number of the binary interface, `SHARPLIGHT_ABI_VERSION` in the header. **Check it first.** It changes
  only when hosts built with an older header would break (a changed signature, struct field, constant or meaning).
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
  belong to it. Results do not depend on the engine and may outlive it. Engines are released with `sharplight_engine_destroy`.
- The results of `sharplight_version` and `sharplight_status_name` are static: never free them.
- Engine handles are opaque numbers that are never reused: a stale handle fails with an invalid argument, it does not crash.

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
| `DEVICE_LOST` | the driver lost the device; destroy the engine and create a new one |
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
  `catch_unwind`), and may only call `sharplight_free` and the three functions without an engine. Others fail with `INVALID_STATE`.
- The library cannot be unloaded: NativeAOT does not support `dlclose` / `FreeLibrary`. It installs handlers for hardware faults
  (SIGSEGV, SIGFPE) that pass on faults outside its own code to the handlers installed before.
- Several engines may exist at once; GPU devices are not shared between them, the CPU kernels' threads and the feature toggles
  (`SHARPLIGHT_*` switches) are process-wide.

## Engine

`sharplight_engine_create` takes:

- `storage_root` (required, absolute): the folder of everything the engine writes (compiled kernels in `cache/artifacts`, kernel sources
  in `cache/shaders`). `SHARPLIGHT_HOME`, `SHARPLIGHT_COMPILATION_CACHE`, a portable marker and the `storage.json` of an installed Studio
  have no influence. Several engines and processes may share a root.
- `providers`: which of `metal`, `vulkan` and `cpu` to register, all by default. A provider without a driver is not an error: it lists no
  devices, and the reason is logged. The order is fixed (the one above), not the host's.
- `log_callback`, `log_user_data`, `log_level`: with a callback nothing the engine says goes to stderr. That includes the lines of the diagnostic
  switches (`SHARPLIGHT_LOAD_TIMING=1` and others), which arrive at debug level with the category `diagnostics`; they carry no engine, so
  every engine with a callback gets them. Drivers and Slang may still write to stderr on their own. Without a callback the messages of
  `log_level` and above go to stderr.

Creating an engine opens no device.

## Devices

`sharplight_engine_devices` lists the devices of the available providers, GPUs first, without opening them: id (`provider:index`), provider,
name, kind (discrete, integrated, virtual GPU, CPU, other), vendor, driver, UUID, total and free memory, features. `free_memory_is_exact`
is 0 when the figure was not measured. The same GPU can be listed by several providers; its `uuid` is then the same.
A software Vulkan device (llvmpipe) has the kind CPU, and is not the CPU provider's device.

`sharplight_engine_select_device` resolves one selection, the same syntax loading uses: `auto` (or NULL), `gpu`, `cpu`, a provider name, a GPU
index or an id. `auto` prefers discrete over integrated GPUs, then the most free memory, and falls back to the CPU; for that it opens the
GPUs it compares. It does not know a model: loading with `auto` may choose differently when the model does not fit.
The chosen device is logged.

## Adding to the API

1. Declare the function and its structs in `sharplight.h`; structs start with `uint32_t struct_size` and grow at the end only.
2. Add the managed struct (same order) and the export in `Exports`, with its body in `Guard`.
3. Put shared logic into Core, Serving or Hosting; the native layer only translates.
4. Extend `tools/c-api-check/smoke.c`. `run.sh` also compares the library's exports with the header.
5. A change that breaks existing hosts raises `SHARPLIGHT_ABI_VERSION` and `NativeVersion.Abi` together.
