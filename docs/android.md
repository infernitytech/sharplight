# Android

Target: Sharplight as an on-device runtime on Android (arm64): ONNX models on the CPU first, then small LLMs, then the GPU through
Vulkan and phone NPUs. Plan and competitors: [roadmap.md](roadmap.md) "Android (later)". Tracking issue: #32.

## Status

What exists, and what has been checked where:

| Area | State |
| --- | --- |
| CPU kernels | NEON / `sdot` paths exist for every hot kernel (macOS track #31, #64, #241, #293, #302, #328, ...); checked on Apple M1 / M6 and Neoverse N2 (`linux-arm64` CI), not on a phone core (Cortex-A7xx / X, A5xx). |
| Kernel files | `CpuTopology` (affinity list, caches, capacities), `CpuAffinity` (`SHARPLIGHT_CPU_PIN`), `MappedMemory` (`madvise`) take Android like Linux (`CpuTopology.HasLinuxKernel`: `OperatingSystem.IsLinux()` is false on Android). |
| big.LITTLE | `CpuTopology.PerformanceCpus`: the allowed CPUs with ≥ 0.5 of the fastest one's `cpu_capacity` (≥ 0.75 of its `cpuinfo_max_freq` where the kernel has no capacities). On Arm64 the default thread count is their number (`CpuParallel.DefaultThreads`), the pin order puts them first, and the CPU device reports `performance_cores`. Unit-tested on recorded sysfs values, not measured on a phone. |
| Vulkan loader | `VulkanLibrary.Resolve` loads `libvulkan.so` on Android (`VulkanProviderOptions.LibraryPath`, else `SHARPLIGHT_VULKAN_LIBRARY` or the C API's `sharplight_engine_options.vulkan_library`, overrides). |
| Vulkan mobile profiles | `vulkan:android-adreno` / `-adreno-wave128` / `-mali` / `-xclipse` / `-powervr` (#710, see "Vulkan mobile profiles" below): compile-only, checked without a phone. |
| Build | C API as a NativeAOT `linux-bionic-arm64` / `linux-bionic-x64` library, packaged and checked in CI (`.github/workflows/android.yml`, #708, "Build" below): CPU smoke test and LLM / ONNX outputs equal to the desktop's, in Android's user space on arm64 and x64 and on an x86_64 emulator. .NET for Android apps reference the `net11.0` packages as they are. No Vulkan kernel compiler on the device by default: precompiled packages only (#798, "Vulkan kernels on the device" below); opt-in: Slang built for Android (`Sharplight.Native.KernelCompiler.Android`, #849 / #1114). |
| Sample app | `samples/android/Sharplight.AndroidSample` (#709, "Sample app" below): mnist-12 (ONNX) on a drawn digit and SmolLM2-135M-Instruct chat on the CPU provider, with the CPU device's capabilities and tok/s. Built in CI as a universal APK; the self-test passes on the x86_64 emulator (#807: `v128`, 11.2 tok/s); not yet run on a phone. |
| NPU | Not started. |

Unchanged on purpose: the MoE experts-on-disk readers stay Linux-only (`io_uring` is blocked by Android's app seccomp policy, the
thread reader works anywhere); `NativeHeap.Trim` calls glibc's `malloc_trim` only on Linux.

## Open steps

The follow-up issues of #32 carry the details; in order:

1. **Build** (CPU, #708, done; below): the C API for `linux-bionic-arm64` / `-x64` in CI, the managed libraries checked for `net11.0-android`.
   First CI runs: #797; release assets and NuGet (#799, done): `sharplight-c-<version>-linux-bionic-arm64|x64.tar.gz` and
   `Sharplight.Native`'s `runtimes/linux-bionic-*/native`.
2. **Smoke test** (#708, done; below): the C API smoke test and SmolLM2-135M / mnist / squeezenet against the desktop, in Android's user
   space (arm64, x64) and on the x86_64 emulator. GitHub has no arm64 runner with KVM, so there is no arm64 *emulator* run.
3. **Sample app** (#709, done; below): .NET for Android, an ONNX model and a small LLM on the CPU.
4. **Phones** (#711, needs hardware or a device farm: at least one Adreno and one Mali device): CPU numbers against onnxruntime + XNNPACK and
   llama.cpp, then `i8mm` / SME2 kernels and the thread-count rule above re-checked.
5. **Vulkan mobile profile** (#710, done as far as possible without a phone; below): profiles and workaround table exist. Kernels without
   shaderFloat16 declare no `Float16` (#746, below). Subgroups 8 / 32 / 64 (#748) and 16 (#761, a lavapipe
   built from Mesa main) ran on live drivers (below); open: 128 (Adreno wave128) and real phones (#749). The emulator's Vulkan is not representative.
6. **NPU** (#712, later): QNN / Hexagon, NeuroPilot, LiteRT for fixed-shape graphs.

## Build

Two routes, both checked in #708:

- **Native apps (C / C++ / Kotlin through JNI, Rust, ...): the C API** as a NativeAOT shared library for the RID `linux-bionic-arm64`
  (and `linux-bionic-x64` for emulators / Chromebooks): `RID=linux-bionic-arm64` with `tools/aot-check/publish.sh` (adds
  `-p:DisableUnsupportedError=true -p:PublishAotUsingRuntimePack=true`; .NET calls the RID unsupported, it works) and the NDK's llvm
  `bin/` first on `PATH` (ILC links with its `clang`). The library needs only `libc.so`, `libm.so`, `libdl.so` and `libz.so`, is built for
  API 24 (Android 7.0) and names itself (`-soname libSharplight.Native.so`, `Sharplight.Native.csproj`): bionic's linker resolves the
  exports' version `V1.0` by the SONAME, and ILC writes none ("cannot find libSharplight.Native.so from verneed[0]" without it).
  `packaging/c-api/package.sh linux-bionic-arm64 ...` packages it without Slang (the publish brings linux-arm64's glibc Slang through the RID
  fallback, which cannot load on Android; Vulkan therefore has no kernel compiler on the device, see "Vulkan kernels on the device"; `SLANG_BIONIC_DIR` adds
  the Android build of Slang, #849), and checks the NEEDED list, the
  SONAME and that no glibc symbol version is referenced. In this build `OperatingSystem.IsLinux()` is true and `IsAndroid()` false.
  **Shipped** (#799) like the desktop runtimes ([c-api.md](c-api.md) "Distribution"): the release `v<version>` has
  `sharplight-c-<version>-linux-bionic-arm64.tar.gz` and `-linux-bionic-x64.tar.gz` (+ `-symbols.tar.gz`; `include/`, `lib/libSharplight.Native.so`,
  licenses), and the NuGet package `Sharplight.Native` has `runtimes/linux-bionic-arm64/native/libSharplight.Native.so` (and `-x64`), which
  `android-arm64` / `android-x64` resolve to through the RID graph. c-api.yml calls android.yml (`packages-only`: build + container checks)
  and ships its `c-api-linux-bionic-*` artifacts; in an app, put the library into `jniLibs/arm64-v8a/` (Gradle) or let NuGet copy it.
- **.NET for Android apps (`net11.0-android`):** reference the `net11.0` packages as they are; no Android target framework of their own is
  needed. A `dotnet new android` app (min API 24) referencing Core, Cpu, Vulkan and the GGUF / ONNX importers builds an android-arm64 APK in
  Release without warnings (android workload 37.2, .NET 11 SDK): CoreCLR with its JIT, Android's crypto. There `IsAndroid()` is true and
  `IsLinux()` false (`CpuTopology.HasLinuxKernel`). The sample app below is such an app.

**Crypto.** In the NativeAOT bionic build .NET's `System.Security.Cryptography` loads OpenSSL, which Android does not have: the first
`SHA256.HashData` aborts the process ("No usable version of libssl was found"), it does not throw. The engine's content hashes (prefix-cache
blocks, compilation cache keys, kernel keys, copy checks) therefore go through `Sharplight.Runtime.Sha256` (Core), which runs a managed
SHA-256 when the runtime was built for `linux-bionic` (`SHARPLIGHT_MANAGED_SHA256=1` forces it elsewhere). Use it instead of `SHA256` /
`IncrementalHash` in every library the C API loads. `HttpClient` / TLS (Hub downloads) would abort the same way and is not part of the C API.

**CPU instruction set.** ILC's default Arm64 target (armv8.0) keeps `Dp.IsSupported` / `Rdm.IsSupported` as run-time checks with the
`sdot` code compiled (#707, [native-aot.md](native-aot.md) "CPU instruction set"), so the library runs the `neondot` tier on phones that have dotprod and still loads on armv8.0 cores
(Cortex-A53 / A73). `Sharplight.Cpu.targets` sets no Arm64 instruction set; a host can pass `IlcInstructionSet` itself. The check below
reports `isa=neondot`, `dotprod=true`, `rdm=true` for the arm64 build. `linux-bionic-x64` stays at ILC's x86-64-v2 too (#797), the
Android x86_64 ABI's baseline (SSE4.2, POPCNT), not the desktop's x86-64-v3: the emulator's virtual CPU on GitHub's runners lacks the v3
sets (both x64 programs aborted with "The current CPU is missing one or more of the required instruction sets"), and its other users
(Chromebooks with Atom / Celeron cores) often lack AVX2 as well. It runs the `v128` tier (no FMA): about the speed of the desktop's
`SHARPLIGHT_CPU_ISA=v128`; an app that targets AVX2 machines only can publish with `-p:IlcInstructionSet=x86-64-v3`.

**Checks** (`.github/workflows/android.yml`; results as annotations: `bench/arm64/read_ci_results.py --workflow android.yml --aot`):

- `tools/android-check/bionic-run.sh PROGRAM ...` runs a bionic program in Android's user space without an emulator: the
  `termux/termux-docker:<arch>` image holds Android's `/system` (bionic's linker, libc, ...) and runs on the host's kernel and CPU (docker or
  podman; `BIONIC_QEMU` + `BIONIC_ROOTFS` run it through qemu user mode instead, e.g. arm64 on an x86-64 host). It mounts the working
  folder, `/tmp`, `$RUNNER_TEMP` and `BIONIC_MOUNTS`, and passes `HOME`, `TMPDIR`, `LD_LIBRARY_PATH` and `SHARPLIGHT_*`. The image's rootfs
  belongs to its user 1000 (`/system` links to `$PREFIX/opt/aosp`), readable by that user only, so as any other uid bionic's linker
  cannot load `/system/bin/sh` (`library "libc++.so" not found`; the runners are uid 1001, #797): the script runs programs in a local copy
  `localhost/sharplight-bionic:<arch>-<base image id>` whose `/system` tree everyone may read, made once per base image.
- `tools/c-api-check/run.sh` takes `RID=linux-bionic-*` with `CC` = the NDK's clang (or `C_API_HOST` = a smoke host built elsewhere: the
  NDK has no arm64 Linux host tools) and `C_API_EXEC=tools/android-check/bionic-run.sh`.
- `tools/android-check/Sharplight.AndroidCheck` (NativeAOT, the same RID) writes the CPU device's capabilities, the greedy continuation of
  a fixed prompt and the first output of each ONNX model for a seeded input; `tools/android-check/compare.py` compares it with the same
  program on the desktop runtime at the Android run's tier (`tools/android-check/desktop-tier.sh`: `SHARPLIGHT_CPU_ISA`, and
  `DOTNET_EnableAVX=0` for the x86-64-v2 x64 build, since the JIT's `v128` tier still fuses multiply-adds: with the tier alone the
  greedy ids part at step 4, with both they and the ONNX outputs are bit-identical to a NativeAOT x86-64-v2 build, checked locally on
  linux-x64): equal ids and ONNX outputs within 1e-4 required.
- The emulator job (x86_64, API 35, KVM) runs both through adb as the shell user (`tools/android-check/emulator.sh`): Android's kernel, sysfs
  view and SELinux policy.

Measured on fedora-blackwell (Ryzen 9 9950X; the local emulator 37.1 segfaults on its 7.1 kernel, so container / qemu runs only):

| Run | isa | SmolLM2-135M Q8_0, 32 greedy ids | mnist-12 / squeezenet1.1-7 | C API smoke test |
| --- | --- | --- | --- | --- |
| linux-bionic-x64, termux-docker | avxvnni | equal to the desktop at avxvnni | bit-identical | passed |
| linux-bionic-arm64, termux rootfs under qemu-aarch64 7.2 `-cpu max` | neondot | equal to the desktop (x64) | 1.3e-7 / 0 of the largest value | passed (14 s) |

The x64 desktop runs bit-identical outputs at the same tier, so a difference on the arm64 runner (N2, the same `neondot` kernels on both
sides) is a bug, not rounding. (The x64 row is from before #797, when linux-bionic-x64 was compiled for x86-64-v3.)

First CI runs (#797; runs 46830241643 and 46831253133 of main, GitHub's ubuntu-24.04 / ubuntu-24.04-arm, NDK of the runner image):

- **build:** NativeAOT publish of the library 2:00-2:56 min per RID, the AndroidCheck publish 18-28 s; the package is 25 MB, its library
  needs `libdl.so libz.so libm.so libc.so` only; the smoke host builds with the NDK's `<arch>-linux-android24-clang`. Nothing to fix.
- **container:** docker exists on the arm64 image and pulls `termux/termux-docker:aarch64`; both smoke tests failed at once because the
  image's files are readable only by its uid 1000 (above), fixed by the prepared copy. The arm64 CPU comparison has not run yet.
- **emulator** (`sdk_gphone64_x86_64`, Android 15 / API 35, kernel 6.6.50-android15, 2 CPUs, ABIs x86_64 + arm64-v8a with native bridge
  `libndk_translation.so`): as the shell user `/sys/devices/system/cpu/cpu0/cpu_capacity` does not exist (no SELinux denial; the
  emulator's CPUs have no capacities, so `CpuTopology` sees one cluster), `cpufreq/cpuinfo_max_freq` reads ("2") and
  `cache/index3/size` reads (16384K). The x64 AndroidCheck and the C smoke test aborted on the missing x86-64-v3 sets (fixed above); in
  the earlier run the x64 AndroidCheck got past that check (the smoke test of the same run did not) and its load failed with "Model does not fit: needs 0.31 GiB"
  on the image's default 2 GB, so the job now asks for 4 GB (`ram-size`) and the check prints the memory the planner sees.
  Unlike expected, the arm64 build *runs* through the native bridge from adb shell: `isa=neon` (the translation hides dotprod and rdm),
  SmolLM2's 32 greedy ids in 53.1 s ("The capital of France is Paris. Paris is the largest city in France ..."), mnist-12 33 ms,
  squeezenet1.1-7 1143 ms (argmaxes 5 and 418, as the desktop's).
- **sample app:** the APK publish failed: its global `-warnaserror` turned the engine libraries' nullable / cref warnings into errors.
  The sample's csproj now sets `TreatWarningsAsErrors` for its own code instead. In run 46833556079 (#807) the publish passed (2:42 min,
  31 MB APK with `lib/arm64-v8a` and `lib/x86_64`) and the emulator's self-test passed in 21 s (results in "Sample app" below).

Second round (#851; runs 46833556079 and 46948769959 of main, the first ones with #797's fixes):

- **build / sample app:** green (library publish 2:17 min arm64, 3:15 min x64; APK publish 3:46 min, 31 MB; self-test 21 s, `isa=v128`,
  digit 7 p=0.9999, "The capital of France is Paris." with 1309 ms to the first token, 11.1 tok/s).
- **container (both arches):** the prepared image works: the C smoke test passes in Android's user space ("smoke test passed") on both
  runners. The step still failed on stderr: termux-docker's `/entrypoint.sh` asks termux's own `id` (readable by uid 1000 only) whether
  it runs as root (`/entrypoint.sh[9]: id: not found`), and the smoke test's engine without a log callback wrote the Information line
  "No kernel compiler: Slang ... GPU providers run only precompiled kernels" (#798, no Slang in bionic packages) to stderr, as documented
  for engines without a callback. The prepared image now has its own entry point (`/sharplight-entrypoint.sh`, image tag suffix `-2`) and
  that engine logs from Warning up. The `log 3 ... Model 'model-3' failed to load: Tensor 'rope_freqs.weight' extends beyond the end of the
  file` line quoted with the failure is the smoke test's own truncated-file case on stdout, not the cause. The CPU comparisons
  (`android-check linux-bionic-* container`) have not run yet: they come after the smoke step.
- **emulator:** the C smoke test passes (`chat: ... prompt 124 (cached 110), generated 31, prefill 453 ms, decode 1790 ms`), the arm64
  build runs through the native bridge, and the new `cpu:` notice reads "Android virtual processor, v3 flags present: avx f16c abm" (no
  AVX2, FMA, BMI1/2, MOVBE: x86-64-v2 is right), MemTotal 4014408 kB, MemAvailable 1926044 kB at `ram-size` 4096M, cgroup v1 `memory:/`.
  The x64 AndroidCheck ran (the `emulator x86_64` step passed). "CPU check against the desktop" failed with only "exit code 1" readable;
  the desktop run and the tier now report through `ci-step.sh` / annotations, and emulator.sh annotates the x64 check's own lines
  (memory, LLM text, ONNX). Separately, main from #781 on could not open any GGUF through `AddGgufImporter()` (MiniCPM-o's token2wav
  importer had the format name "gguf", and `ModelImporterCatalog` keeps one importer per format), which would have failed every desktop
  check; fixed in #851 (`GgufImporterRegistrationTests`).

Third round (#1004; run 46953187409 of main `f54ed5d6`, the first one with #851):

- **build / sample app:** green (library publish 2:21 min arm64, 2:22 min x64; APK publish 2:33 min, 31 MB; emulator self-test 21 s,
  `isa=v128`, digit 7 p=0.9999, "The capital of France is Paris." with 1179 ms to the first token, 8.7 tok/s).
- **container (both arches):** the smoke step is green ("c-api-check: passed", arm64 34 s, x64 7 s): the own entry point and the quiet
  smoke engine fixed the stderr failures. The Android side of the CPU check passed too (`linux-bionic-* check (container)`, 1-2 s), and
  the tiers were right: `SHARPLIGHT_CPU_ISA=neondot` on the arm64 runner, `SHARPLIGHT_CPU_ISA=v128 DOTNET_EnableAVX=0` on x64.
- **emulator:** the x64 check reads `isa=v128`, `fma=false`, 2 threads, 3.83 GiB total / 1.82 GiB available; SmolLM2's 32 greedy ids in
  2.0 s ("The capital of France is Paris. Paris is the largest city in France and the capital of the French department of the northern
  part of the country. ..."), mnist-12 argmax 5 = 1.52219, squeezenet1.1-7 argmax 418 = 7.279 (51 ms). The C smoke test and the arm64
  build through the native bridge pass as before.
- **the "exit code 1" of the desktop check:** all three desktop runs (`... check (desktop)`, emulator and both containers) failed in
  18-33 s before the program started: `dotnet run` builds Sharplight.AndroidCheck, and Nerdbank.GitVersioning failed on the container /
  emulator jobs' shallow checkout ("Shallow clone lacks the objects required to calculate version height", MSB4018). That was the
  emulator's "exit code 1" since #797 too (it predates #781); the build and sample jobs had `fetch-depth: 0` already. Both jobs now check
  out the full history, and `ci-step.sh` passes the `android-check:` lines of a passing check (CPU, memory, LLM text, ONNX) on in its
  notice, so the container's own results are readable as well. The comparisons themselves (`android-check <rid> container`,
  `android-check emulator x86_64`) have therefore not run yet: #1004's follow-up reads them on the next run. For reference, the same
  check on the desktop at other tiers gives the same ONNX argmaxes and leading values (Apple M6 at `neondot`: mnist 5 = 1.52219,
  squeezenet 418 = 7.279; text "Paris is a city known for its historical landmarks ...", as expected at another tier).

Fourth round (#1014; run 46963805889 of main `68340393`, the first one with #1004): every job ran its comparison; build, sample app, the
arm64 container and the emulator are green, the x64 container's comparison failed.

- **build / sample app:** green (library publish 2:13 min arm64, 2:23 min x64; APK publish 2:33 min; emulator self-test 22 s, `isa=v128`,
  digit 7 p=0.9999, "The capital of France is Paris." with 1228 ms to the first token, 10.3 tok/s).
- **the desktop checks** build and run now (`... check (desktop)` 1:37-2:05 min with the build): the full checkout fixed them.
- **container arm64** (`android-check linux-bionic-arm64 container`): `isa=neondot`, dotprod / rdm true, 4 threads on both sides; SmolLM2's
  32 greedy ids equal ("The capital of France is Paris. Paris is the largest city in France and the capital of the French department of the
  Espace de Paris. Paris is known for its iconic landmarks such as"; 0.2 s in the container, 1.0 s on the desktop), mnist-12 and
  squeezenet1.1-7 bit-identical (argmax 5 = 1.52219, 418 = 7.279). Passed.
- **emulator x86_64** (`android-check emulator x86_64`): `isa=v128`, `fma=false` on both sides (desktop `SHARPLIGHT_CPU_ISA=v128
  DOTNET_EnableAVX=0`), 32 ids equal ("... of the northern part of the country. Paris is known for its historical landmarks,", the same
  text as #1004's emulator run; 2.6 s on the emulator, 1.7 s on the desktop), both ONNX outputs bit-identical. Passed.
  **emulator arm64 (translated):** `isa=neon` against the desktop's `v128`, so the loose comparison: ids part at step 17 ("... department of
  department FRANCE. It is located in the northern part of the country"; 42.6 s through the native bridge), ONNX within 4e-7 of the largest
  value, same argmaxes. A warning, as intended.
- **container x64** (`android-check linux-bionic-x64 container`, EPYC 9V74, 4 threads): the same tier as the desktop (`isa=v128`,
  `fma=false`, `DOTNET_EnableAVX=0` there), ONNX bit-identical, but the greedy ids part at step 18: the container says "... the French
  department of the Espace de Paris. Paris is known for its iconic landmarks such as" (the arm64 runs' text), the desktop "... of the
  northern part of the country ...". The same linux-bionic-x64 build agreed with the same desktop setup on the emulator, so neither the
  build (NativeAOT x86-64-v2 against the JIT without AVX) nor the tier explains it; the container and the emulator differ in their C
  library. A NativeAOT program calls the C library's libm for `MathF.Exp` / `Math.Sin` / ...: termux-docker's bionic is older than the
  emulator's Android 15 one, whose results evidently agree with glibc's here (both may use Arm's optimized routines for `expf` / `exp`
  / `log` / `pow`; the older x86_64 bionic had other implementations of some of them). At the `v128` tier the
  CPU kernels call the scalar `MathF.Exp` for the last n % 4 scores of each softmax row (decode attention, `Simd.ExpShifted`), and RoPE tables come
  from `Math.Pow` / `Math.Sin` / `Math.Cos`, so a different libm moves the attention by an ulp here and there, enough to flip a near tie. Not
  proven yet: the check now writes the bit patterns of those functions' results for 4096 fixed inputs each (`libm` in the JSON), and
  compare.py reports which differ ("libm differs: MathF.Exp n of 4096 (max k ulp)" / "libm equal") and names them in the error of
  differing ids. The next run settles it (#1014's follow-up); if libm is the cause, the kernels' scalar tails should stop calling it.

Fifth round (#1019; run 46966952888 of main `d5fe130`, the first one with #1014's libm fingerprint): libm is the cause.

- **libm fingerprint:** both containers' C library (termux-docker's bionic) rounds the float functions differently from the desktops'
  glibc, the same inputs on arm64 and x64: `MathF.Exp` 415 of 4096 (max 1 ulp), `MathF.Exp+` 427, `MathF.Log` 142, `MathF.Tanh` 5-7,
  `MathF.Sin` 43, `MathF.Cos` 53. The double functions differ too, rarely on x64 (`Math.Exp` 9, `Math.Sin` 2, `Math.Cos` 7, `Math.Pow` 6 of
  4096) and often on arm64 (`Math.Exp` 367, `Math.Pow` 394, `Math.Sin` 124), all by at most 1 ulp.
- **container arm64:** 32 ids equal again despite that: at `neondot` only the last n % 4 values of a softmax / SiLU row call libm.
- **container x64** (Xeon 6973P-C): ids part at step 18 as before (Android "... Espace de Paris ...", desktop "... northern part of the
  country ..."), ONNX bit-identical. At the x86 `v128` tier the softmax (`Simd.ExpShifted`), SiLU, sigmoid and exp loops have no vector
  form (theirs are gated on NEON or AVX2), so every value went through libm's `expf`: a tenth of them 1 ulp off is plenty to flip a near tie.
- **emulator x86_64:** no result: the job ended after 53 s with nothing but the emulator action's "`/usr/bin/sh` failed with exit code 1"
  and no annotation from its script's steps (the sample app step reports first), so the emulator itself did not come up; the job log needs
  a signed-in reader. #1014's run 46963805889 had a result; watch the next run before suspecting the workflow.

The fix (#1019): the CPU kernels no longer call libm's `MathF.Exp` / `MathF.Tanh`. `VectorExp.Exp(float)` is lane 0 of the
four-lane Cephes exp (within 2 ulp; multiply-adds fused with FMA3 / NEON, separate on SSE, so the same bits on every OS of an instruction
set) and `VectorActivations.Tanh(float)` the scalar form of the lane tanh. They replace the scalar softmax / SiLU / sigmoid / exp / ELU /
tanh / GELU-tanh paths, the attention softmaxes and soft-cap, the log-sum-exp / log-softmax rows, the selective scan, gated delta rule,
linear / relative attention, sparse indexer, window pooling, expert prefetch and LSTM. `PlatformMathTests.CpuKernelsDoNotCallLibmExpOrTanh`
keeps them out. Left on libm, with reasons: `MathF.Log` (log-softmax / log-sum-exp subtract the same value from a whole row, so argmaxes
don't move), the unary `Sin` / `Cos` / `Log` / `Pow` ops and the double-precision functions (RoPE tables, erf, softplus): a 1-ulp double
difference changes the rounded float about once in 2^29 values. The x64 container's ids are checked on the next android.yml run of main.

Sixth round (#1026; run 46971192979 of main `60b34a44`, the first one with #1019): every comparison passes again.

- **container x64** (`android-check linux-bionic-x64 container`, Xeon 6975P-C, `isa=v128`, `fma=false`, 4 threads on both sides): SmolLM2's 32
  greedy ids equal ("The capital of France is Paris. Paris is the largest city in France and the second most populous city in the European
  Union. It is located in the northern part of the country and is"; 0.6 s in the container, 1.6 s on the desktop), mnist-12 and
  squeezenet1.1-7 bit-identical (argmax 5 = 1.52219, 418 = 7.279). The libm notice still reads "differs" with the same counts as round
  five (`MathF.Exp` 415 of 4096, `MathF.Log` 142, ...): the fingerprint calls libm directly, the kernels no longer do. The text differs
  from rounds four and five on the desktop too, as expected: `VectorExp.Exp` rounds differently from glibc's `expf` as well.
- **container arm64:** still equal (`neondot`, "... second most populous city in the European Union. Paris is known for its iconic
  landmarks such as the Eiffel"; 0.2 s against 1.1 s), ONNX bit-identical; libm differs as in round five.
- **emulator x86_64:** back (round five's 53-s failure did not repeat, so it was the runner, not the workflow): `isa=v128`, 2 threads, 32
  ids equal (the x64 container's text; 2.6 s on the emulator, 1.8 s on the desktop), both ONNX outputs bit-identical. Its Android 15
  bionic differs from glibc only in `MathF.Tanh` 5, `Math.Exp` 2, `Math.Sin` 124 and `Math.Cos` 119 of 4096 (the float `exp` / `log` agree,
  which is why it matched before #1019). **emulator arm64 (translated):** `isa=neon` against `v128`, so the loose comparison: ids part at
  step 11 now (step 17 before; "... the capital of the French department of department FRANCE ..."), mnist within 3.9e-7 of the largest
  value, same argmax. A warning by design (different tier).
- **build / sample app / C smoke tests:** green (library publish 2:15 min arm64, 2:51 min x64; APK publish 2:27 min).

So the Android CPU results agree bit for bit with the desktop at the same tier on all three targets, and libm is out of the kernels'
reach for `exp` / `tanh`. The remaining libm users (`MathF.Log`, the unary `Sin` / `Cos` / `Log` / `Pow` ops, the double functions) did
not move an id here.

## Sample app

`samples/android/Sharplight.AndroidSample` (#709) is a one-screen .NET for Android app (`net11.0-android`, min API 24, CoreCLR + JIT,
package `dev.sharplight.sample`). It references Core, Cpu and the GGUF / ONNX importers as project references and runs everything on the
CPU provider:

- **CPU device**: name, OS / RID and every capability, `isa` (`neondot` = the `sdot` kernels), `performance_cores` (big.LITTLE choice),
  `threads`, `dotprod`, `rdm` first.
- **Digit (ONNX)**: a pad to draw a digit with a finger; *Classify* crops the ink, fits it into 20×20 inside 28×28 (MNIST's preprocessing)
  and runs mnist-12 (compiled once, batch 1): the digit, the ten probabilities and the run time.
- **Chat (LLM)**: a question for SmolLM2-135M-Instruct Q8_0 (`ITextGenerator`, ChatML prompt, greedy, streamed), time to the first token
  and decode tok/s.

Models live in the app's external files folder `/sdcard/Android/data/dev.sharplight.sample/files` (`adb push` writes there without root);
*Download models* fetches the missing ones and checks their SHA-256. The chat model is unsloth's SmolLM2-135M-Instruct Q8_0 (pinned
revision, `ModelStore`): the bartowski file of the C API smoke test answers ChatML prompts by repeating the question (llama.cpp does the
same; the file has no chat template and EOS id 0), so it is fine for greedy-id checks but no chat model.

Build (needs `dotnet workload install android`, a JDK ≥ 17 and the Android SDK; hence not in `Sharplight.slnx`):

```
dotnet build samples/android/Sharplight.AndroidSample -t:InstallAndroidDependencies -p:AndroidSdkDirectory=$ANDROID_HOME -p:AcceptAndroidSDKLicenses=True
dotnet publish samples/android/Sharplight.AndroidSample -c Release -o out    # out/dev.sharplight.sample-Signed.apk
adb install out/dev.sharplight.sample-Signed.apk
```

The APK holds android-arm64 (phones) and android-x64 (emulators), 31 MB, signed with the SDK's debug key. `-p:RuntimeIdentifiers=...` on the
command line breaks the build (the global property reaches the libraries); change the project's `RuntimeIdentifiers` for one ABI.

**Self-test.** Started with the boolean extra `selftest` (`adb shell am start -n dev.sharplight.sample/dev.sharplight.sample.MainActivity
--ez selftest true`), the app draws a fixed 7, asks "What is the capital of France?" and logs `selftest device ...`, `selftest onnx digit=...`,
`selftest llm tokens=... tok_s=... text=...` and `selftest done` (or `selftest failed: ...`) under the logcat tag `SharplightSample`.
`tools/android-check/sample-app.sh APK OUT_DIR` installs the APK, pushes the models (`SAMPLE_ONNX`, `SAMPLE_LLM`), runs the self-test and
requires the digit 7 and "Paris" in the reply. The first line, `selftest kernel-compiler ...`, says whether the APK's Slang loads (the Vulkan
variant only, #1114, "Shipping the Android Slang" below; `SAMPLE_EXPECT_KERNEL_COMPILER=1` requires it). android.yml's `sample` job builds the APK (artifact `android-sample-apk`), the emulator job
runs the script before the C API checks. The same classes on the desktop (Ryzen 9 9950X, avx512vnni): the 7 at p = 1.000 in 38 ms,
"The capital of France is Paris." (7 tokens, 174 ms to the first). The local emulator segfaults on fedora-blackwell's kernel, so the
device numbers so far are the CI emulator's; phones are #711.

**On the CI emulator** (#807, run 46833556079 of main: `sdk_gphone64_x86_64`, Android 15 / API 35, 2 vCPUs, 4 GB, KVM on an
ubuntu-24.04 runner; notice `android-check sample app`):

| | |
|---|---|
| CPU device | `isa=v128` (the emulator's virtual CPU lacks the x86-64-v3 sets, see "First CI runs"), `threads=2`, `performance_cores=?` (no `cpu_capacity` in sysfs), `IsAndroid()` true |
| mnist-12 | the drawn 7 at p = 0.9999, 244.8 ms (first run in the process, CoreCLR JIT included) |
| SmolLM2-135M-Instruct Q8_0 | "The capital of France is Paris." (7 tokens, ids `504,3575,282,4649,314,7042,30`), 1283 ms to the first token, 11.2 tok/s decode |
| whole self-test step | 21 s including install, model push and app start |

`adb push` into `/sdcard/Android/data/dev.sharplight.sample/files` works on API 35 as the shell user (no push warning), so the app
downloaded nothing. These are emulated x86_64 cores at the `v128` tier, not a phone's (`neondot`) numbers.

## Vulkan kernels on the device

The Vulkan provider compiles its kernels at run time with Slang (`libslang-compiler`). Slang ships no Android (bionic) build, so with the
default packages **the Vulkan provider on a phone runs precompiled kernels only** (#798): a phone gains nothing from compiling what a desktop
can compile for its GPU class ahead of time (#710 profiles), and the compiler is large. An app that wants GGUF / ONNX on the phone's GPU
without a precompile step adds the Android build of Slang (#849, below; opt-in package `Sharplight.Native.KernelCompiler.Android` or the
`-slang` release archives, #1114); `KernelCompiler` then finds it next to the Sharplight libraries
with no code change.

### Slang built for Android (#849)

`tools/android-check/build-slang.sh [work] [out] [ABIs]` builds Slang from source with the NDK (r28c by default, downloaded into the work
folder): the tag of SlangShaderSharp's version in `Directory.Packages.props` (2026.22), so device and desktop compile the same SPIR-V.
Upstream has Android CMake presets (docs/building.md "Android build": host generators first, then a cross build) but publishes no
binaries. The script uses the presets' feature set with the release workflow's flags (LTO), builds only the `slang` target
(`libslang-compiler.so`) without slangc / slangi / slang-rt / the proxy / DXIL / the record-replay layer / the embedded core-module
source, links with `--gc-sections --icf=all` and strips. It checks each library: the ABI's machine, `NEEDED` only `libc` / `libm` /
`libdl` (libc++ is static), no glibc symbol versions. Output: `out/linux-bionic-arm64/libslang-compiler.so` (and `-x64`), split debug
information under `symbols/`, Slang's license and `BUILD-INFO.txt`. ~8 min on 48 cores. Artifact store:
`builds/slang-2026.22-android-bionic.tar.gz` (both ABIs, no symbols).

| | linux-arm64 (SlangShaderSharp) | linux-bionic-arm64 (#849) | linux-bionic-x64 |
| --- | --- | --- | --- |
| `libslang-compiler.so` | 30.5 MB | 26.5 MB (12.2 MB gzip) | 29.9 MB (13.3 MB gzip) |
| `libslang-glslang.so` | 9.6 MB (not shipped, #1112) | not built (below) | not built |

- **API level 28** (Android 9), not the engine's 24: Slang's process code (`slang-unix-process.cpp`) calls `posix_spawn`, which bionic has
  from API 28. The Vulkan provider needs Vulkan 1.3, which Android 13+ devices ship, so no phone that could use it is lost. On an older
  device the library does not load, and the probe reports the compiler as unavailable (precompiled kernels only), as without it. Upstream's
  presets use API 31. The `slang-dispatcher` executable needs API 28 as well; the script does not build it.
- **No `slang-glslang`.** It holds SPIRV-Tools, which Slang loads for spirv-opt (at the default optimization level), linking and
  validation. Without it Slang returns its own SPIR-V and logs `failed to load downstream compiler 'spirv-opt'`. Slang 2026.22 opens it as
  `libslang-glslang-2026.22.so`, but SlangShaderSharp ships `libslang-glslang.so`, so the Linux desktop never loaded it either: with a copy
  under the versioned name, `data.slang:gather` shrinks from 4312 to 2964 bytes. Since #1112 every platform compiles SPIR-V at
  optimization level 0, which never loads it, and no package ships it (docs/notes/gpu-common.md "SPIR-V optimization"). Leaving it out of
  the Android build gives the device the desktop's SPIR-V byte for byte, and saves 7 MB. `WITH_GLSLANG=1` builds it under the versioned
  name (for experiments with spirv-opt only).
- **Same SPIR-V as the desktop.** `tools/android-check/slang-smoke.cpp` compiles one kernel through a `dlopen`ed Slang with
  `SlangKernelSession`'s settings (spirv_1_6, SPIR-V emitted directly, optimization level 0, row-major, `vk_mem_model` with `SL_VULKAN_MEMORY_MODEL`).
  `tools/android-check/slang-compare.sh` replays a `SHARPLIGHT_DUMP_KERNELS` folder through the desktop library (SlangShaderSharp's
  linux-x64) and through the Android one, and requires identical bytes. All 2238 kernels of an `AndroidProfileTests` run (decoder layer
  and vision graph for every `vulkan:android-*` class, with and without the optional features) came out identical on x86_64 and on arm64
  (9031898e6dc8, 32 parallel runs: 8 min for x86_64, 46 min for arm64 under qemu). Both run in Android's user space without a container
  engine or user namespaces: x86_64 with the program linked with
  `--dynamic-linker=<termux-docker rootfs>/system/bin/linker64` and `LD_LIBRARY_PATH=<rootfs>/system/lib64` (that image's linker is too
  old to run a program given as an argument); arm64 under `qemu-aarch64-static -cpu max -L <termux-docker aarch64 rootfs>` (Ubuntu's
  qemu-user-static package, extracted with `dpkg-deb -x`). The images' layers come straight from Docker Hub's registry API.
  Sharplight's managed post-passes (`SpirvHalfConversions` without `fp16`) run after Slang on every platform alike: 4 of 12 sampled dumps
  differ from Slang's raw output only by them (Float16 capability dropped, GLSL.std.450 packs).
- **Packages: opt-in** (Q62 on #849: the default Android packages stay library-only, so apps do not grow by 26-30 MB per ABI). Shipped
  since #1114, see "Shipping the Android Slang" below. `SLANG_BIONIC_DIR=<build-slang.sh out> packaging/c-api/package.sh linux-bionic-* ...`
  still adds `lib/libslang-compiler.so` to a C API package and checks it like the library: ELF machine, `NEEDED`, no glibc versions (a
  glibc Slang passed in that way fails). Without it the package stays the library alone.
- Not yet run on a phone (#711): compile time on a phone's cores and real drivers' acceptance of the kernels are open. Under qemu one
  compile, including the global session (core module), takes ~8 s of emulated time.

### Shipping the Android Slang (#1114)

**CI.** `.github/workflows/android.yml`'s `slang` job runs `build-slang.sh` with NDK r28 (the runner image's r28 when it has one, else
the script's r28c download) and caches the output with `actions/cache`, keyed by Slang version, NDK revision and the script's hash
(uncached 30-60 min on the 4-core runner; afterwards seconds). It builds `slang-smoke` for both ABIs, packs the release archives and
uploads them as artifact `c-api-linux-bionic-slang` (c-api.yml calls android.yml, so its `nuget` / `publish` / nightly jobs see them like
the `c-api-<rid>` archives). The `container` jobs (arm64 on ubuntu-24.04-arm, x64 on ubuntu-24.04: Android's user space through
termux-docker, no qemu) then dump the kernels of `AndroidProfileTests.KernelsLowerWithinTheClassLimits` (~2,200 SPIR-V kernels, compile-only
profile devices, no GPU) and run `slang-compare.sh` on 120 of them (`SLANG_COMPARE_SAMPLE`, one container per kernel, ~2 s each): the
runner's SlangShaderSharp library and the Android build must give the same bytes (annotation `android-check slang <rid>`). Locally (x64,
podman): 20 of 2,227 dumps identical in 37 s.

**Release assets** (release branches, with the other C API archives): `sharplight-c-<version>-linux-bionic-arm64-slang.tar.gz` and
`-x64-slang.tar.gz` (`packaging/c-api/package-slang-android.sh`): `lib/libslang-compiler.so`, `BUILD-INFO.txt` (Slang tag and commit, NDK,
API level), `README.md`, `licenses/` (Apache-2.0 WITH LLVM-exception, Slang's own `LICENSE-slang.txt`), `THIRD-PARTY-NOTICES.md`. Unpack
`lib/` next to `libSharplight.Native.so` (`jniLibs/<abi>/`).

**NuGet package `Sharplight.Native.KernelCompiler.Android`** (same feeds and versions as `Sharplight.Native`; packed by
`packaging/c-api/pack-nuget.sh` from those archives, which checks that `runtimes/` holds exactly
`runtimes/linux-bionic-arm64/native/libslang-compiler.so` and `runtimes/linux-bionic-x64/native/libslang-compiler.so`). NuGet unions native
assets across packages, so for a `Sharplight.Native` consumer the file lands next to `libSharplight.Native.so`; `Sharplight.Native` itself
stays the library alone in its bionic folders (the c-api.yml check). License expression `Apache-2.0 WITH LLVM-exception` (the files are
Slang's).

**.NET for Android apps** (managed route: Sharplight.Vulkan → Sharplight.Shaders → SlangShaderSharp). NuGet's RID graph takes
`android-arm64` → `linux-bionic-arm64` → `linux-arm64`, and SlangShaderSharp has no bionic folder, so the restore hands an `android-*` build
its glibc `libslang-*.so` (~30 MB per ABI) that bionic's linker cannot load. The .NET 11 Android SDK (workload 37.2) already leaves native
files from non-Android `runtimes/` folders out of the APK (`_ResolvedNativeLibraries` in `Microsoft.Android.Sdk.AssemblyResolution.targets`);
checked on fedora-ws: the sample's Vulkan variant without the opt-in package is 33.5 MB with no `libslang*`, also with the target below
turned off. `Sharplight.Shaders`' buildTransitive targets (`SharplightDropGlibcSlangOnAndroid`, after `ResolvePackageAssets`) drop every
SlangShaderSharp native asset when `RuntimeIdentifier` starts with `android` anyway, so neither the copy-local / publish items nor conflict
resolution see them whatever the workload does; `-p:SharplightKeepGlibcSlangOnAndroid=true` keeps them. With `Sharplight.Native.KernelCompiler.Android` referenced, its bionic
`libslang-compiler.so` is the APK's only Slang file (60 MB APK: 26.5 + 29.9 MB uncompressed for the two ABIs) and `KernelCompiler` loads it. The sample app's Vulkan variant checks both (`-p:SharplightSampleVulkan=true`, optionally
`-p:SharplightKernelCompilerVersion=<version> -p:RestoreAdditionalProjectSources=<folder with the .nupkg>`): android.yml's `sample-vulkan`
job packs the package from the `slang` job's archives, publishes the variant and checks the APK with `tools/android-check/apk-slang.sh`
(exactly `lib/<abi>/libslang-compiler.so` per ABI, bionic ELF, no glibc symbol versions); the emulator job runs that APK's self-test with
`SAMPLE_EXPECT_KERNEL_COMPILER=1`: the `selftest kernel-compiler` line must report `slang=loaded` (x86_64 bionic Slang) and the Vulkan
provider must not report the compiler missing.

What happens without the compiler (`KernelCompiler` in Sharplight.Shaders: probed once by the same resolution as the compiler's own imports,
the C API's "next to this library" included):

- Kernels a package holds (the SPIR-V code tier of `sharplight-convert precompile x.slm --profile vulkan:android-adreno|android-adreno-wave128|android-mali|android-xclipse|android-powervr`,
  or of a profile exported from the device) and kernels in the artifact store load as everywhere: the code tier is binary-free, the driver
  builds the pipelines.
- Any other kernel fails the load with `KernelCompilerUnavailableException`: "Kernel `<file>:<entry>` (SpirV) is not among the model's
  precompiled kernels, and this process cannot compile kernels: Slang (`libslang-compiler.so`) is not next to the Sharplight libraries nor
  on the library search path. Without a kernel compiler the Vulkan provider runs only precompiled kernels: precompile the model for this
  GPU's class, e.g. `sharplight-convert precompile <model>.slm --profile vulkan:android-adreno|...` ... with the context length and slots it
  is loaded with (--ctx, --slots: kernels depend on them), and load the .slm; GGUF, ONNX and Hugging Face files need the compiler." So a
  GGUF / ONNX file on the Vulkan provider of a phone fails at load with that message; the CPU provider runs it. A package precompiled for
  another class (other subgroup size, without `fp16`, ...) fails the same way, and so does one precompiled for other sizes (below; precompile
  once per size the app loads with, the runs add up).
  The CLI tools print it as `error: <message>` (exit code 2); the C API returns it from the load (`SHARPLIGHT_ERROR_INTERNAL`, the message
  in `error`, starting with `KernelCompilerUnavailableException:`).
- The provider stays available (it can run packages); its availability reason says so: "Vulkan 1.3, 1 usable device(s); no kernel compiler
  (...): runs precompiled kernels only (sharplight-convert precompile --profile vulkan:android-*)". The C API logs "No kernel compiler: ...;
  GPU providers run only precompiled kernels." at information level when the engine is created.

`SHARPLIGHT_KERNEL_COMPILER=off` makes a desktop process behave the same (Slang present but not used), to check packages without a phone:
`NoKernelCompilerTests` (no device) and `TwoStagePrecompilationTests.WithoutAKernelCompilerOnlyPrecompiledKernelsRun` (any Vulkan device:
lavapipe, MoltenVK; a profile's SPIR-V code tier runs with no compile, an empty one fails with the hint) cover it.

**Checked end to end on Linux lavapipe (#848, fedora-blackwell, Mesa llvmpipe 256 bits: subgroup 8, `fp16`, `int_dot`; empty
`SHARPLIGHT_COMPILATION_CACHE`).** Both tests above pass there (`DeviceStageProducesKernelBinaries...` / `DamagedForeign...` skip: no
`VK_KHR_pipeline_binary`). With SmolLM2-135M Q8_0 (the C API smoke model):

- `sharplight-convert convert` → `profile --device vulkan:0 -o lvp.json` → `precompile x.slm --profile lvp.json` stores 104 SPIR-V
  kernels (2.2 MiB, 6 s). `sharplight x.slm --provider vulkan -p ... -n 32 --trace` then gives the same 32 greedy ids as the GGUF with Slang,
  both with `SHARPLIGHT_KERNEL_COMPILER=off` and with the CLI's `libslang-*` files deleted (the real probe; `--devices` shows the reason
  "Slang (libslang-compiler.so) is not next to the Sharplight libraries nor on the library search path"), on the session path and on the
  plain `-p` path.
- The GGUF fails at load with the message (first missing kernel `data.slang:fill`), no crash, no `DllNotFoundException`. The CLI printed it
  as an unhandled exception with a stack trace before #848; `CommandRunner.Guard` now prints `error: <message>` for it, also when the load
  wraps it. A package precompiled for `vulkan:android-mali` (subgroup 16) fails on lavapipe the same way.
- C API (NativeAOT linux-x64 library with `libslang-*` removed from its folder, a host with `storage_root`, provider `vulkan`): the engine
  logs "No kernel compiler: Slang (libslang-compiler.so) is not next to the Sharplight libraries ...; GPU providers run only precompiled
  kernels.", a load of the GGUF returns `SHARPLIGHT_ERROR_INTERNAL` with the message in `error` (the host log gets "Model 'model-1' failed
  to load: ..."), the engine is destroyed cleanly; the precompiled .slm loads and chats.
- **Kernels depend on the load's sizes.** The C API's default 4 slots / 4096 tokens matched `precompile`'s defaults and loaded; 2 slots
  / 512 tokens failed (`data.slang:cache_write` missing), 8 slots / 32768 tokens too (`rope.slang:rope_row`). So precompile with the
  `--ctx` / `--slots` (and `--batch`, `--kv-tokens`) the app loads with. Since #857 a second `precompile --profile` for the same profile
  with other sizes adds its kernels to the stored code-tier set (union, model-format.md), so one package serves several sizes: after
  `precompile x.slm --profile lvp.json`, `... --ctx 512 --slots 2` and `... --ctx 32768 --slots 8` (4 new kernels each), `sharplight serve`
  with `SHARPLIGHT_KERNEL_COMPILER=off` loads and answers at 4 / 4096, 2 / 512 and 8 / 32768, while the package precompiled once still fails
  at the other two.

## Vulkan mobile profiles

`VulkanProvider` implements `IKnownDeviceCatalog` with Android GPU capability classes (`VulkanMobileProfiles`, #710), so
`sharplight-convert precompile x.slm --profile vulkan:android-mali` and Studio's *Precompile for other devices…* compile for them without
a phone, as for `cuda:<model>` / `metal:<family>`:

| Id | Subgroup | Shared memory | Workgroup threads |
| --- | --- | --- | --- |
| `android-adreno` | 64 (64-128) | 32 KiB | 1024 |
| `android-adreno-wave128` | 128 | 32 KiB | 1024 |
| `android-mali` | 16 | 32 KiB | 512 |
| `android-xclipse` | 32 (32-64) | 32 KiB | 1024 |
| `android-powervr` | 32 | 16 KiB (the Vulkan minimum; a guess until checked) | 512 |

Every class has no matrix units (so GEMMs are shader math), and no cross-workgroup hand-offs (`cross_workgroup_fences` false). Its only
base feature is `subgroup_ops`. `fp16`, `int_dot` and `subgroup_size_control` are optional features (`KnownDeviceOptions.OptionalFeatures`):
the Android profiles do not require them. The figures are typical reports of each class, not one phone's. A real device's exported profile
is the exact one (#749).

Storage-buffer range: kernels address memory through buffer device addresses only, never through storage-buffer descriptors, so the
baseline's 128 MiB `maxStorageBufferRange` bounds nothing. What does bound is `maxMemoryAllocationSize`: a larger buffer needs sparse
binding, which phones lack. So `MatMul` / `Gather` / `MatMulId` / `CodebookMatMul` / convolution weights above it are split into row
ranges before placement (#747, #758, #768, `WeightSplitting`,
docs/hardware.md); the profile devices split the same weights. The profiles record `max_storage_buffer_range`, `max_memory_allocation` and `sparse_binding`.

`AndroidProfileTests` (Sharplight.Vulkan.Tests, no device: Slang only) lowers an LLM decoder layer and a small ONNX-style vision graph for
each class, with and without the optional features. It checks the SPIR-V of every kernel:
- no cooperative-matrix capability;
- no integer-dot capability without `int_dot`;
- no `Float16` without `fp16` (#746: Slang compiles `f16tof32` / `f32tof16` through the 16-bit float type and declares `Float16` for it;
  on devices without `fp16` the SPIR-V compiler rewrites those conversions to GLSL.std.450 `UnpackHalf2x16` / `PackHalf2x16`,
  `SpirvHalfConversions`, and drops the type and the capability; f16 arithmetic keeps it, but the lowering emits that only with `fp16`);
- workgroups within `max_workgroup_threads`;
- shared memory within the class's limit.

The test found that the SIMT `gemm` 64-row tile (17 KB) and `gemm_wide` (32 KB) were compiled on 16 KiB devices. Now only the tiles that fit
are compiled (`GraphLowerer.SimtTileHeights`).

`AndroidProfileDeviceTests` (#748) runs the same graphs on a live Mesa driver with mobile limits and compares them with the CPU provider:
the llvmpipe (lavapipe) and RADV devices, opened with every matrix feature, `fp16`, `bf16`, `fp8` and `int_dot` disabled and
`ConcurrentWorkgroups` 64; the decoder layers run a 64-row prompt and a 1-row decode step. Two diagnostic device options
(`DeviceOptions`, Vulkan only) mirror other classes on desktop drivers:
- `SubgroupSize = n` pins the kernels and pipelines to another size of the driver's range (`VK_EXT_subgroup_size_control`); a size outside
  it, or a device without subgroup size control, fails the open;
- `MaxSharedMemoryBytes = bytes` caps the shared memory the lowering may use (16384: the PowerVR class).

Run on fedora-blackwell (Mesa 26, Ryzen 9950X iGPU): subgroups 8 (llvmpipe, 256 bits), 32 and 64 (RADV), each also with 16 KiB of shared
memory. Every weight format and the vision graph agree with the CPU (largest relative RMS 2.3e-4, Q6_K on RADV; the others ≤ 7e-6).
After #746 RADV's Q6_K prompt step missed the bound (8.7e-4 against 4.2e-4 on one logit, all RADV cases; #980): GLSL.std.450 leaves
`PackHalf2x16`'s rounding to the driver, and RADV truncates (`v_cvt_pkrtz_f16_f32`; 10200 of the test's 20508 conversions differed from
round-to-nearest-even, overflow gave 65504 instead of infinity), which biased the f16 KV cache. `SpirvHalfConversions` now rounds the value to
f16 precision, ties to even, with integer operations before the pack (cache key `half-conversions-3`), so every driver gets `OpFConvert`'s
result; `AndroidProfileDeviceTests.HalfConversionsRoundToNearestEven` checks it bit for bit, and Q6_K is back at 2.3e-4.

Subgroup 16 (Mali, #761) runs on llvmpipe at 512 bits (`LP_NATIVE_VECTOR_WIDTH=512`), but only from Mesa 27: before it the NIR translator's
`lp_build_pack` (`lp_bld_nir_soa.c`, packing two 32-bit halves into 64-bit values) writes 2 × 16 shuffle indices into a 16-entry stack array,
and the process aborts with "stack smashing detected" while compiling the SIMT gemm (`MatMulTests` too, without mobile limits). Mesa
fixed it in commit 06cfd2aee ("gallivm: size NIR pack shuffles for two entries per lane", MR 45279, 2026-10-14) on main only:
26.3.0 and 26.3.1 still have the bug. Fedora 44's 26.1.6 has it as well. The test skips llvmpipe at 16 lanes before Mesa 27 (main builds report
26.99.99 and count as fixed) instead of aborting. `tools/android-check/build-lavapipe.sh` builds Mesa main's lavapipe without root (Fedora:
`dnf download` of the -devel packages, the installed LLVM linked statically, assertions and the stack protector on). Then:

```
VK_DRIVER_FILES=~/scratch/lavapipe/inst/share/vulkan/icd.d/lvp_icd.x86_64.json LP_NATIVE_VECTOR_WIDTH=512 \
  dotnet Sharplight.Vulkan.Tests.dll -class Sharplight.Vulkan.Tests.AndroidProfileDeviceTests
```

Run on fedora-blackwell (Mesa main 8a48e5f, LLVM 22.1.8): subgroup 16, also with 16 KiB of shared memory. Every weight format and the vision
graph agree with the CPU, and the whole `MatMulTests` class passes at 512 bits (339 tests, 28 skipped). Not run: 128 (Adreno wave128), which
no desktop driver here has.

Driver bugs go into `VulkanDriverWorkarounds.All`: one entry per bug, keyed on vendor id (Qualcomm 0x5143, ARM 0x13B5, Samsung 0x144D,
Imagination 0x1010), `VkDriverId`, a raw `driverVersion` range and a device-name substring. An entry can disable features, cap workgroup
threads or shared memory, or turn cross-workgroup hand-offs off. `PhysicalDeviceInfo` applies the entries before the code generator sees the
device, and lists them in the `driver_workarounds` capability. `SHARPLIGHT_VK_WORKAROUNDS=0` ignores the table. The table is empty until a
phone shows a bug.
