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
| Vulkan loader | `VulkanLibrary.Resolve` loads `libvulkan.so` on Android (`SHARPLIGHT_VULKAN_LIBRARY` overrides). |
| Vulkan mobile profiles | `vulkan:android-adreno` / `-adreno-wave128` / `-mali` / `-xclipse` / `-powervr` (#710, see "Vulkan mobile profiles" below): compile-only, checked without a phone. |
| Build | Not built for Android yet: no `android-arm64` / `linux-bionic-arm64` target in the solution, packaging or CI. |
| Sample app | None yet. |
| NPU | Not started. |

Unchanged on purpose: the MoE experts-on-disk readers stay Linux-only (`io_uring` is blocked by Android's app seccomp policy, the
thread reader works anywhere); `NativeHeap.Trim` calls glibc's `malloc_trim` only on Linux.

## Open steps

The follow-up issues of #32 carry the details; in order:

1. **Build** (CPU, #708): NativeAOT `linux-bionic-arm64` shared library (the C API, `src/Sharplight.Native`) and the managed libraries for
   `net11.0-android`, in CI (GitHub's Ubuntu runners have the Android SDK / NDK). ILC compiles Arm64 for armv8.0 unless told otherwise,
   but `Dp.IsSupported` (the `sdot` tier) and `Rdm` stay run-time checks there (ILC's optimistic sets; measured for linux-arm64 /
   win-arm64 in #707, [native-aot.md](native-aot.md) "CPU instruction set"), so no `IlcInstructionSet` should be needed; check
   `--devices` (`isa=neondot`) of the first `linux-bionic-arm64` build.
2. **Smoke test** (#708) on the emulator (arm64 system image, CPU only): load a small ONNX model and SmolLM2-135M, compare with the desktop output.
3. **Sample app** (#709, .NET for Android) running an ONNX model and a small LLM on the CPU.
4. **Phones** (#711, needs hardware or a device farm: at least one Adreno and one Mali device): CPU numbers against onnxruntime + XNNPACK and
   llama.cpp, then `i8mm` / SME2 kernels and the thread-count rule above re-checked.
5. **Vulkan mobile profile** (#710, done as far as possible without a phone; below): profiles and workaround table exist. Open: kernels
   that declare `Float16` without shaderFloat16 (#746), subgroups of 16 and 128 on a live driver (#748 ran 8 / 32 / 64, below),
   real phones (#749). The emulator's Vulkan is not representative.
6. **NPU** (#712, later): QNN / Hexagon, NeuroPilot, LiteRT for fixed-shape graphs.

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
ranges before placement (#747, #758, `WeightSplitting`,
docs/hardware.md); the profile devices split the same weights. The profiles record `max_storage_buffer_range`, `max_memory_allocation` and `sparse_binding`.

`AndroidProfileTests` (Sharplight.Vulkan.Tests, no device: Slang only) lowers an LLM decoder layer and a small ONNX-style vision graph for
each class, with and without the optional features. It checks the SPIR-V of every kernel:
- no cooperative-matrix capability;
- no integer-dot capability without `int_dot`;
- no `Float16` without `fp16`, apart from the kernels listed in `KnownFloat16Kernels` (#746);
- workgroups within `max_workgroup_threads`;
- shared memory within the class's limit.

The test found that the SIMT `gemm` 64-row tile (17 KB) and `gemm_wide` (32 KB) were compiled on 16 KiB devices. Now only the tiles that fit
are compiled (`GraphLowerer.SimtTileHeights`).

`AndroidProfileDeviceTests` (#748) runs the same graphs on a live Mesa driver with mobile limits and compares them with the CPU provider:
the llvmpipe (lavapipe) and RADV devices, opened with every matrix feature, `fp16`, `bf16`, `fp8` and `int_dot` disabled and
`concurrent_workgroups` 64; the decoder layers run a 64-row prompt and a 1-row decode step. Two diagnostic device settings
(`DeviceOptions.Settings`, Vulkan only) mirror other classes on desktop drivers:
- `subgroup_size=n` pins the kernels and pipelines to another size of the driver's range (`VK_EXT_subgroup_size_control`); a size outside
  it, or a device without subgroup size control, fails the open;
- `max_shared_memory=bytes` caps the shared memory the lowering may use (16384: the PowerVR class).

Run on fedora-blackwell (Mesa 26, Ryzen 9950X iGPU): subgroups 8 (llvmpipe, 256 bits), 32 and 64 (RADV), each also with 16 KiB of shared
memory. Every weight format and the vision graph agree with the CPU (largest relative RMS 2.3e-4, Q6_K on RADV; the others ≤ 7e-6). Not run:
16 (Mali) — llvmpipe at 512 bits (`LP_NATIVE_VECTOR_WIDTH=512`) aborts while compiling the SIMT gemm ("stack smashing detected" in Mesa's
`lp_build_pack`; `MatMulTests` abort the same way without mobile limits), and 128 (Adreno wave128): no desktop driver here has it.

Driver bugs go into `VulkanDriverWorkarounds.All`: one entry per bug, keyed on vendor id (Qualcomm 0x5143, ARM 0x13B5, Samsung 0x144D,
Imagination 0x1010), `VkDriverId`, a raw `driverVersion` range and a device-name substring. An entry can disable features, cap workgroup
threads or shared memory, or turn cross-workgroup hand-offs off. `PhysicalDeviceInfo` applies the entries before the code generator sees the
device, and lists them in the `driver_workarounds` capability. `SHARPLIGHT_VK_WORKAROUNDS=0` ignores the table. The table is empty until a
phone shows a bug.
