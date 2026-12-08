# NativeAOT, the C API and Android

Agent notes moved from CLAUDE.md (#1065). AOT compatibility rules, the C API (`src/Sharplight.Native`) and its distribution, ICU-free text handling, Android. User-facing docs: docs/native-aot.md, docs/c-api.md, docs/android.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Android (#32, docs/android.md): `OperatingSystem.IsLinux()` is false on Android; code reading `/proc` / `/sys` or calling Linux
  syscalls must test `CpuTopology.HasLinuxKernel` (or `IsLinux() || IsAndroid()`). On Arm64 big.LITTLE hosts the CPU default thread count is
  the performance cores (`CpuTopology.PerformanceCpus`, `CpuParallel.DefaultThreads`). No device run exists yet.
  Android build (#708, docs/android.md "Build", `.github/workflows/android.yml`): the C API as NativeAOT `linux-bionic-arm64|x64`
  (`RID=linux-bionic-arm64` with tools/aot-check/publish.sh and the NDK's llvm bin on PATH; there `IsLinux()` is true, `IsAndroid()` false);
  shipped (#799) as release assets and `Sharplight.Native`'s `runtimes/linux-bionic-*/native` through c-api.yml's `android` job, which calls android.yml
  (`workflow_call`, `packages-only`: build + container only; its build job uploads `c-api-<rid>` for c-api.yml's nuget / publish jobs);
  .NET for Android apps use the net11.0 packages as is. Never call `SHA256` / `IncrementalHash` in engine libraries: bionic NativeAOT has no
  OpenSSL and the first hash aborts the process; use `Sharplight.Runtime.Sha256` (managed there). Locally, bionic programs run in Android's user
  space through `tools/android-check/bionic-run.sh` (termux-docker via podman; arm64 with `BIONIC_QEMU` / `BIONIC_ROOTFS`); fedora-blackwell has the
  SDK / NDK r27d in `~/Android/Sdk` and the android workload, but its emulator (37.1) segfaults on the 7.1 kernel.
  First CI runs (#797, #851): bionic-run.sh runs programs in a prepared copy of the termux image (its files are readable by uid 1000 only; own entry
  point, termux's needs `id`); the C smoke test fails on any stderr line, so engines there without a log callback log from Warning up;
  `linux-bionic-x64` is compiled for x86-64-v2 (the emulator's CPU has no AVX2), so desktop comparisons need `DOTNET_EnableAVX=0`
  (`tools/android-check/desktop-tier.sh`); the arm64 build runs on the x86_64 emulator through `libndk_translation` (`isa=neon`).
  Every CI job that builds a project (also `dotnet run`) needs `fetch-depth: 0`: Nerdbank.GitVersioning fails on a shallow checkout (#1004).
  NativeAOT programs take `MathF.Exp` / `Math.Sin` / ... from the C library's libm, so bionic versions and glibc may round them differently: the
  x64 container's greedy ids parted from the desktop's at the same tier, the emulator's did not (#1014). AndroidCheck writes a `libm`
  fingerprint and compare.py reports its differences (termux-docker's bionic: `expf` 1 ulp off glibc for ~10 % of inputs, #1019). So CPU
  kernels call `VectorExp.Exp(float)` / `VectorActivations.Tanh(float)`, never `MathF.Exp` / `MathF.Tanh` (`PlatformMathTests` scans for them).
  Sample app (#709, docs/android.md "Sample app"): `samples/android/Sharplight.AndroidSample` (net11.0-android, not in the slnx: needs the android
  workload); android.yml builds the APK and runs its logcat self-test on the emulator (`tools/android-check/sample-app.sh`). bartowski's SmolLM2-135M-Instruct
  GGUF (the C API smoke model) is no chat model (repeats ChatML prompts, in llama.cpp too): chat samples use unsloth's file.
  Vulkan mobile (#710, docs/android.md "Vulkan mobile profiles"): `vulkan:android-*` known profiles (`VulkanMobileProfiles`), `AndroidProfileTests`
  checks every kernel's SPIR-V against them without a device; no Slang in the Android packages (#798; an NDK build of Slang is opt-in, #849: `tools/android-check/build-slang.sh`, API 28, `libslang-compiler.so` only,
  `SLANG_BIONIC_DIR` for package.sh, same SPIR-V as the desktop by `slang-compare.sh`; CI-built, cached and shipped opt-in since #1114: android.yml
  `slang` job, `-slang` release archives, NuGet `Sharplight.Native.KernelCompiler.Android`; Sharplight.Shaders' buildTransitive targets drop
  SlangShaderSharp's glibc libraries from `android-*` builds): `KernelCompiler.IsAvailable` false → only stored kernels
  run, others fail with `KernelCompilerUnavailableException` naming `--profile vulkan:android-*` (`SHARPLIGHT_KERNEL_COMPILER=off` emulates it;
  checked end to end on lavapipe, CLI and C API, #848: kernels depend on `--ctx` / `--slots`, so precompile with the load's sizes; repeated
  `precompile` runs merge their code-tier sets, so one package can hold several sizes, #857; the CLI tools print the
  exception as `error: ...` through `CommandRunner.Guard`); a new kernel must fit 16 KiB of shared memory / 512 threads where the profile says so
  and declare no `Float16` without the fp16 feature: `f16tof32` / `f32tof16` are fine (without fp16 `SlangCompiler.SpirvWithoutFloat16` rewrites them
  to `UnpackHalf2x16` / `PackHalf2x16`, `SpirvHalfConversions`, #746; the pack's rounding is the driver's, RADV truncates, so the rewrite
  rounds to nearest even with integer ops first, #980), `half` arithmetic, loads or vectors only behind `DeviceFeatures.Float16`. Driver bugs go into `VulkanDriverWorkarounds.All`, not into lowering vendor checks.
  `AndroidProfileDeviceTests` (#748) runs them live on llvmpipe / RADV with mobile limits; Vulkan device options `DeviceOptions.SubgroupSize` / `MaxSharedMemoryBytes`
  pin another subgroup size of the driver's range / cap shared memory (diagnostics). llvmpipe at `LP_NATIVE_VECTOR_WIDTH=512` (subgroup 16) aborts in Mesa's `lp_build_pack` before Mesa 27 (fix 06cfd2aee, not in 26.3.1; #761); the test skips such drivers, `tools/android-check/build-lavapipe.sh` builds Mesa main's lavapipe without root.

- NativeAOT (#628, docs/native-aot.md): every `src/` library is `IsAotCompatible`; IL2xxx / IL3xxx are build errors there (#657,
  `trimming.globalconfig` via Directory.Build.props) (source-generated JSON contexts, `(JsonNode)` casts in `JsonArray.Add`, no anonymous
  types in JSON). `tools/aot-check/run.sh [model [device...]]` publishes an AOT executable rooting all of them (CI step "NativeAOT check",
  with SmolLM2-135M-Instruct Q8_0 on the CPU: chat, stream, json_schema, health, metrics; macos.yml job `aot` on Metal + CPU, hardened
  runtime without allow-jit; each step an `aot-step <name>` annotation via `tools/aot-check/ci-step.sh`, read with
  `bench/arm64/read_ci_results.py --aot`, #685); without clang use `CPP_LINKER=gcc` (68a2a82ba96a).
  C API (#649, docs/c-api.md): `src/Sharplight.Native` (NativeAOT shared library, the composition root of its providers; `include/sharplight.h`),
  checked by `tools/c-api-check/run.sh`; exports go through `Exports.Guard`, structs grow at the end only, `AppContext.BaseDirectory` is the
  host's folder there. Storage is explicit: `DeviceOptions.Storage` (from `AddSharplightStorage(layout)` through `DeviceInventory`,
  `PrecompileOptions.Storage`, Studio's `EngineServices.Storage`; #644, docs/storage.md "Embedding the engine"), no new
  `StorageLayout.Resolve(StorageEnvironment.Process)` in device code; code that opens devices must set it.
  Model lifecycle (#663): handles in `NativeHandles` (`HandleTable`, never reused); plan-fit / load / unload go through
  `IModelHostManager` (models registered pinned under unique names only while loaded), prepare through `IModelHostManager.PrecompileAsync`
  (`ModelPrecompilation`: portable stage on a profile device, device stage via `IExecutionProvider.StoreDeviceCodeAsync`, then
  `TrimCompilers`); `DeviceUse` closes the devices (`DeviceInventory.CloseDevices`) when no model is loaded. Callbacks run inside
  `NativeCallbacks.Enter/Exit`. Chat requests (#664): `NativeEngine.OnChat` leases a loaded model (no lazy load) and runs
  `ModelService.Submit` / `WarmUpAsync` (prefix-only prefill, Core) on the calling thread (`NativeChat`; text callbacks come there).
  `SHARPLIGHT_SMOKE_MODEL=<gguf> [SHARPLIGHT_SMOKE_DEVICES="cpu vulkan"] tools/c-api-check/run.sh` also loads a model (`RID=osx-arm64|win-x64`
  on those OSes, `C_API_LIB=<package>/lib` tests a package instead of publishing; `SHARPLIGHT_SMOKE_CONTEXT` / `_KV_TOKENS` / `_NO_PREPARE=1`
  for a customer's options and a cold load, #684; publish once and pass `C_API_LIB` + `C_API_INCLUDE=<lib>/include` to rerun). Distribution (#665, c-api.md "Distribution"): `c-api.yml`
  builds each RID on its runner, `packaging/c-api/package.sh` lays out `sharplight-c-<version>-<rid>` and refuses unlisted publish files (add a
  new native dependency there; osx-* lists `libsharplight_cpu.dylib`, the CPU provider's optional SME kernel, #1803, which `NativeCpuLibrary` finds beside
  the library through `@loader_path`; linux-x64 lists `libsharplight_cpu.so`, the AMX kernels, #2036: in a C host `AppContext.BaseDirectory` is
  the host executable's folder and .NET 11's ILC links `libSharplight.Native.so` without a RUNPATH, so `NativeCpuLibrary` looks in the folder of
  its own image from `/proc/self/maps` (#2390); the CPU device's `native_cpu_library` capability says "loaded" or why not; C hosts read it from `sharplight_device.capability_*`, and
  `tools/c-api-check/run.sh` requires "loaded" whenever the publish has the library, #2395), `packaging/c-api/Sharplight.Native.Package.csproj` packs the NuGet `Sharplight.Native` (not in the solution);
  RIDs linux-x64 / linux-arm64 / osx-arm64 / win-x64 / win-arm64. Linux links against .NET's glibc 2.27 sysroot (#697): `AOT_SYSROOT=$(python3 -I
  tools/aot-check/sysroot.py <rid> <dir>)` for `publish.sh` (needs clang + lld; no Docker, fetches only the image's sysroot layer), package.sh's
  `GLIBC_MAX` is 2.34 (Slang's floor; without the sysroot ubuntu-24.04 needs 2.38 for `fmod` / `fmodf`, #696). First run (#706): both Linux packages `GLIBC_2.34`; the `floor` job runs the linux-x64 package's smoke test in `almalinux:9` / `ubuntu:22.04` containers; the ubuntu-24.04-arm image needs `libvulkan1` installed for lavapipe. First CI run (#696): Windows'
  import library comes from `bin/.../native/` via the csproj's `PublishImportLibrary` (Slang's `libslang-glslang` is no longer published, #1112);
  passing package steps put their report into the `aot-step` notice;
  samples in `samples/c-api` (C, Rust without crates). CUDA (#1120): `NativeCuda` in the csproj (linux-x64 / win-x64, or a RID-less x64
  build) references Sharplight.Cuda + Sharplight.Cuda.Runtime (`CudaTargetRid=$(RuntimeIdentifier)`, else CI without a driver fetches
  nothing) and defines `NATIVE_CUDA`; `cuda` sits after `vulkan` in `s_providers`, NVRTC is taken from next to the library
  (`NativeLibraries.CudaRuntimeDirectory` → `CudaProviderOptions.RuntimeDirectory`, unless `SHARPLIGHT_CUDA_RUNTIME_DIR`); package.sh lists
  NVRTC + the six fp headers and copies NVIDIA's license from `src/Sharplight.Cuda.Runtime/obj/cuda-redist/*/<rid>/`; the NuGet package excludes
  them (size limit). Checked with `SHARPLIGHT_SMOKE_DEVICES="cuda cpu"` from the package on an RTX 4090. ABI 2 (#1090, 0.6): names `sharplight_<object>_<verb>` / `_get_<what>`, booleans as
  `flags` bits, `reserved` padding only last (or right after `struct_size`); the engine options' process-wide fields (`vulkan_library`,
  `vulkan_devices`, `device_memory_limit`, `max_allocation`, `feature_toggles`) become `FeatureToggles.Apply` in `NativeEngine`'s constructor
  (`InvalidOperationException` → `INVALID_STATE`); every C API rename goes into migration.md "C API (ABI 2)" by hand (no ApiCompat); live transcription (#959, c-api.md "Live transcription"): `sharplight_model_options.task`
  = "speech-recognition" registers a `HostedModelKind.TaskModel` model, `NativeEngine.StartLive` leases it and `NativeLiveTranscription` feeds pushes
  through an unbounded `Channel<AudioBuffer>` into `TranscribeLiveAsync` on a task of its own (callbacks there; one per model via
  `NativeModel.Live`; `Release` drains then aborts it). Check with `SHARPLIGHT_SMOKE_SPEECH_MODEL=~/models/speech-gguf/canary-180m-flash-Q8_0.gguf
  SHARPLIGHT_SMOKE_SPEECH_WAV=~/models/audio/jfk.wav [SHARPLIGHT_SMOKE_SPEECH_DEVICE=cpu SHARPLIGHT_SMOKE_SPEECH_PACE=1] tools/c-api-check/run.sh`;
  on fedora-blackwell set `VK_DRIVER_FILES=.../lvp_icd.x86_64.json` unless the session has the GPU (Vulkan sees it regardless of CUDA's mask).
  Tasks (#1485, c-api.md "Tasks"): `task` accepts every `TaskKindClients.ClientTypes` kind (hosted kind from `TaskKindClients.HostedKind`);
  request functions go through `NativeEngine.OnTask<TClient, T>` (lease + `ITaskClientModel.FindClient`, concurrent calls allowed) and write
  results with `NativeBlock` (`Exports.Tasks.cs`, `NativeTaskResults`; `Exports` is partial: one `Exports.<Area>.cs` per task family). Smoke:
  `SHARPLIGHT_SMOKE_EMBED_MODEL` / `_RERANK_MODEL` (Qwen3-0.6B GGUF works for both) / `_CLASSIFY_MODEL` / `_TTS_MODEL` + `_TTS_PROJECTOR`
  (~/models/tts/qwen3-tts-gguf customvoice + its mmproj) on `SHARPLIGHT_SMOKE_TASK_DEVICE`. canary-* GGUFs need a language since #1462 and fail
  the speech smoke step (it passes none); use whisper-tiny there (as CI does).
  Buffers (#1518, c-api.md "Output buffers"): large result arrays are reserved with `NativeBlock.ReserveOutput` (the host's
  `sharplight_output_allocator` when the options carry one, else the block); a writer that lets the engine fill a reserved part
  (`NativeTaskResults.EmbeddingInto`, #1531) wraps it in `NativeMemoryManager<T>` and calls `NativeBlock.Free` when the engine throws; per-call recording copies come from `NativeBuffers.Pool`
  (`NativeRecording`, disposed by the export). In-process tests of writers and exports: `tests/Sharplight.Native.Tests` (exports are callable
  through `&Exports.X` function pointers; a stale model handle fails after the arguments are read).
  Text / retrieval tasks (#1490): `Exports.TextTasks.cs` + `NativeTextTaskResults` (entity offsets are converted from UTF-16 to UTF-8 byte
  offsets of the input). These kinds load from `.slm` only: convert with `samples/Sharplight.Convert` (`sharplight-convert convert <hf dir>
  <out.slm>`; ~2-7 s each on CPU) — answerai-colbert-small-v1, splade-ettin-encoder-17m-gooaq, DeBERTa-v3-base-mnli-fever-anli,
  wikineural-multilingual-ner, gliner/gliner_small-v2.1, timeseries/chronos-bolt-tiny; span scoring has a GGUF
  (~/models/gguf/tiny-random-vllm-decision2-f32.gguf). Smoke: `SHARPLIGHT_SMOKE_{COLBERT,SPLADE,ZERO_SHOT,NER,GLINER,DECISION,FORECAST}_MODEL`.
  Span scoring with images and typed decisions (#1497): `SHARPLIGHT_SMOKE_DECISION_IMAGE_MODEL` = tiny-random-clef-vl (artifact
  `models/tiny-random-clef-vl-issue-1249.tar.gz`) converted to `.slm`; `SHARPLIGHT_SMOKE_DECISION_MODEL` also runs `sharplight_model_decide`.
  No ICU (#646, docs/native-aot.md "Globalization (ICU)"): `string.Normalize` is a silent no-op under `InvariantGlobalization`; normalize
  model input with `Sharplight.Text.UnicodeNormalizer` (UAX #15, Unicode 15.1 tables from `tools/unicode/gen-normalization-data.py`) and
  use ordinal / invariant string APIs. CI step "Tokenizers without ICU" reruns the tokenizer tests with `DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1`.
  `tools/aot-check/cli.sh [model]` does the same for the `sharplight` CLI (#631; CI step "NativeAOT CLI"; its AVX-512 companion lines
  are `aot-step cli` annotations of ci.yml and, on win-x64, c-api.yml: `read_ci_results.py --workflow ci.yml --aot`, #750). ci.yml
  main pushes don't cancel the running run (only PRs do): with cancelling, no main run completed for hours (#750). An AOT build only uses
  CPU kernels within `IlcInstructionSet` (`src/Sharplight.Cpu/buildTransitive/Sharplight.Cpu.targets` sets x86-64-v3 for every consumer;
  ILC's default makes CPU prefill 5x slower). ILC never checks AVX-512 at run time unless it is in the baseline (x86-64-v4) (#633).
  Arm64 needs no setting (#707): at ILC's default `Dp` / `Rdm` are run-time checks (optimistic sets) with the `sdot` code compiled, `Sve` is
  compiled out; check what ILC made of an `IsSupported` with `<IlcArg Include="--codegenopt:JitDisasm=Name" />` (+ `JitStdOutFile`), which works for
  cross targets without a linker (docs/native-aot.md "CPU instruction set").
- Rust bindings (#2089, docs/rust.md): `bindings/rust/sharplight-sys/src/bindings.rs` is generated from `sharplight.h` by
  `bindings/rust/sharplight-sys/tools/generate.sh` (bindgen-cli + libclang): rerun it and commit after every header change (its test fails on a
  stale file when bindgen is installed, and compares struct sizes with `cc`). The safe crate `sharplight` wraps a function when Rust exposes it.
  Locally: `SHARPLIGHT_LIBRARY=<publish dir> cargo test --manifest-path bindings/rust/Cargo.toml` (models default to `~/models`, missing ones skip).
- C++ bindings (#2090, docs/cpp.md): header-only `bindings/cpp/include/sharplight/*.hpp`, linked against the library (not loaded). A new
  result field is read with `detail::field` (older libraries), a new callback goes through `detail::CallbackGuard`. Locally:
  `SHARPLIGHT_LIBRARY=<publish dir> bindings/cpp/tools/test.sh` (same `SHARPLIGHT_TEST_*` models as Rust). The headers ship in the C API
  package / NuGet with a CMake config (`bindings/cpp/cmake/`, #2117); c-api.yml builds them with GCC, Clang, Apple clang and MSVC
  `/W4 /WX` (`bindings/cpp/tools/ci-test.sh`), so no constructor parameter named like a member, `detail::flag` for flags, `detail::env`
  instead of `std::getenv`. Never call the C API after `main`
  returned: the runtime has detached the main thread and aborts (the bindings' destructors skip their release calls then).
- Node.js bindings (#2091, docs/node.md): `bindings/node` is a koffi package over the C API. A C API change is mirrored in
  `bindings/node/lib/native.js` (struct layouts, prototypes; since #2118 Node wraps every function, and a function missing from the library is an ABI mismatch at load); `bindings/node/test/layout.test.js` compiles a C program
  against `sharplight.h` and fails on a size or offset drift. Locally: `cd bindings/node && npm install && SHARPLIGHT_LIBRARY=<publish dir>
  npm test` (models default to `~/models`, missing ones skip). koffi runs native calls on its own stack (raised to 16 MiB in native.js).
- Python bindings (#2038, docs/python.md): `bindings/python` is a pure-ctypes package over the C API. A C API change (new function, struct
  field, constant) is mirrored in `bindings/python/sharplight/_native.py` when Python exposes it; `bindings/python/tests/test_layout.py`
  compares every mirrored struct with the header (sizes and offsets) and fails on a drift. Wheels: `bindings/python/tools/build_wheel.py`
  from a package.sh folder; c-api.yml's "Python wheel" step tests the installed wheel on every desktop runtime. Locally:
  `SHARPLIGHT_LIBRARY=<publish dir> pytest bindings/python/tests` (models default to `~/models`, missing ones skip).
  A new binding (#2045): structs after `SpeechResult` in `_native.py` (STRUCTS picks them up for the layout test), results copied into
  frozen dataclasses, every callback through `_core._Guard` (never let an exception unwind into the library), helpers from `_core` (task
  modules are mixins of `Model`; they must not import `_engine` at module level), tests that skip without their model, docs/python.md's table.
  Vision / generation / audio tasks (#2046): one module per group (`_vision.py`, `_generation.py`, `_audio_tasks.py`, mixins of `Model`, helpers from `_core`;
  images in `_images.py`); options with an `output` field get `_images.Output`, so large result arrays land in Python buffers without a
  copy. Their tests find models through `SHARPLIGHT_TEST_<NAME>` / `SHARPLIGHT_SMOKE_<NAME>` (`tests/task_models.py`); the C API loads
  `.slm` / GGUF only, so convert HF folders with `samples/Sharplight.Convert` first.

- WebAssembly (#2092, docs/native-aot.md "WebAssembly"): Mono `browser-wasm` (`wasm-tools` workload; `dotnet workload install wasm-tools` works
  without root on the agent machines' user-level SDKs), not NativeAOT. `tools/wasm-check` (not in the slnx) + `run.sh MODEL` (interpreter;
  `WASM_AOT=1` AOT, ~5.5 min publish); Node comes from PATH or the workload's Emscripten Node pack. Pitfalls met: an SDK `Microsoft.NET.Sdk`
  + `RuntimeIdentifier=browser-wasm` project fails (CoreCLR wasm runtime pack, `wasm-props.json` missing; with `UseMonoRuntime` the
  native relink can't find CoreLib) — use `Microsoft.NET.Sdk.WebAssembly`; `dotnet build` only stages `dotnet.js` (assets via static web
  assets), so run from `dotnet publish`'s `wwwroot`; `dotnet.run(args)` ignores its arguments under Node — pass them with
  `withApplicationArguments`; resource strings are stripped unless `UseSystemResourceKeys=false`. The CPU tier there is `v128` without
  FMA or packed int8 dots: a kernel whose only 128-bit path is NEON runs its scalar loop in WebAssembly (and on x86 below AVX2), so give
  new kernels a generic `Vector128` branch (`Simd.V128.cs`). The emitted symbol map (`WasmEmitSymbolMap`) covers the runtime only; profile
  with `-p:WasmNativeStrip=false` and `node --cpu-prof`.
  Threads (#2125): `WASM_THREADS=N run.sh` (WasmEnableThreads) runs only in a browser — the threaded runtime refuses Node — so
  `browser-run.mjs` serves `wwwroot` cross-origin isolated and drives headless Chrome over CDP (Node's WebSocket, no packages; page and
  worker console lines; `WASM_CHECK_STACKS_AFTER_S=N` prints every worker's call stack for hangs, readable with `WasmNativeStrip=false`).
  A thread only starts on a pre-started web worker (`pthreadPoolInitialSize`): too small a pool hangs in `Thread.Start` with no error, so
  size it (2 × hardwareConcurrency + 8) and bound the thread pool. Every FS call (incl. the model's mmap) runs on the page's thread. Each
  flavor (st / mt × interp / aot) has its own obj folder: an interpreter publish after an AOT one in the same obj failed to start.
- Browser sample (#2126, docs/web.md): `samples/Sharplight.WebSample` + `test/run.sh MODEL` (publish + headless Chromium via Playwright;
  on 9031898e6dc8 Playwright's Chromium needs `LD_LIBRARY_PATH=~/.cache/sl-web/chromelibs` for libnss3 / libnspr4, and
  `CHROMIUM=~/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell`). Pitfalls met: an
  `unsafe` class can't hold `async` methods (CS8652 "updated memory safety rules") — keep `unsafe` blocks local; the worker imports
  `_framework/dotnet.js` by name, so `WasmFingerprintAssets=false` (import maps don't reach workers); on single-threaded wasm queued work
  items run back to back without returning to JavaScript, so a stream needs a timer (`Task.Delay`) per item to reach the page or let a
  Stop message in (`Task.Yield` / `Task.Run` don't); MEMFS maps a file in place only for a shared mapping whose contents are a view of
  the *current* `HEAP8.buffer` (use a getter on `node.contents`; memory growth replaces the buffer). Mono AOT failed on a `[JSExport]`
  converting `double` ↔ `nuint` (LLVM "Invalid cast" compiling the app's `.bc`); pass addresses as `[JSMarshalAs<JSType.Number>] long`.
