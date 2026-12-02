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
| Vulkan loader | `VulkanLibrary.Resolve` loads `libvulkan.so` on Android (`SHARPLIGHT_VULKAN_LIBRARY` overrides). No mobile capability profile yet. |
| Build | Not built for Android yet: no `android-arm64` / `linux-bionic-arm64` target in the solution, packaging or CI. |
| Sample app | None yet. |
| NPU | Not started. |

Unchanged on purpose: the MoE experts-on-disk readers stay Linux-only (`io_uring` is blocked by Android's app seccomp policy, the
thread reader works anywhere); `NativeHeap.Trim` calls glibc's `malloc_trim` only on Linux.

## Open steps

The follow-up issues of #32 carry the details; in order:

1. **Build** (CPU, #708): NativeAOT `linux-bionic-arm64` shared library (the C API, `src/Sharplight.Native`) and the managed libraries for
   `net11.0-android`, in CI (GitHub's Ubuntu runners have the Android SDK / NDK). ILC compiles Arm64 for armv8.0 unless told otherwise,
   so `Dp.IsSupported` (the `sdot` tier) and `Rdm` would be false in an AOT build: pick an `IlcInstructionSet` (e.g. armv8.2-a with
   dotprod, like `Sharplight.Cpu.targets` does for x64) or a run-time dispatch.
2. **Smoke test** (#708) on the emulator (arm64 system image, CPU only): load a small ONNX model and SmolLM2-135M, compare with the desktop output.
3. **Sample app** (#709, .NET for Android) running an ONNX model and a small LLM on the CPU.
4. **Phones** (#711, needs hardware or a device farm: at least one Adreno and one Mali device): CPU numbers against onnxruntime + XNNPACK and
   llama.cpp, then `i8mm` / SME2 kernels and the thread-count rule above re-checked.
5. **Vulkan mobile profile** (#710): no cooperative matrix (shader-math GEMMs), subgroup sizes 16-128, small storage-buffer ranges (no
   limit: kernels use buffer device addresses), weights above `maxMemoryAllocationSize` split into row ranges without sparse binding
   (#747, docs/hardware.md), f16 / int8 arithmetic; per-driver workaround list (Adreno, Mali, Xclipse, PowerVR). The emulator's Vulkan is not
   representative.
6. **NPU** (#712, later): QNN / Hexagon, NeuroPilot, LiteRT for fixed-shape graphs.
