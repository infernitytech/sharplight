# Third-party notices

The Sharplight C API package (`sharplight-c-<version>-<rid>` archives and the `Sharplight.Native` NuGet package) contains:

- **Sharplight** (`libSharplight.Native.*` / `Sharplight.Native.dll`, `include/sharplight.h`): MIT License, `LICENSE`.
- **.NET runtime and libraries** (compiled into the Sharplight library by NativeAOT: the runtime, the base class library,
  Microsoft.Extensions.*): Copyright (c) .NET Foundation and Contributors, MIT License, https://github.com/dotnet/runtime.
- **Slang** (`libslang-compiler.*` / `slang-compiler.dll`), redistributed unmodified from the
  `SlangShaderSharp` NuGet package (version in `Directory.Packages.props` of the Sharplight repository):
  - Project: https://github.com/shader-slang/slang
  - Copyright: the Slang project authors
  - License: Apache License 2.0 with LLVM Exceptions (`licenses/Apache-2.0-WITH-LLVM-exception.txt`)
  - Slang's `slang-glslang` library (glslang and SPIRV-Tools) is not included (#1112): Sharplight compiles SPIR-V without spirv-opt.
  - Android packages (`linux-bionic-*`) hold Slang only when built with `SLANG_BIONIC_DIR` (#849): `libslang-compiler.so`, built
    unmodified from Slang's source tag of the same version with the Android NDK (`tools/android-check/build-slang.sh` of the
    Sharplight repository; the NDK's libc++, Apache-2.0 with LLVM Exceptions, linked statically). Like the desktop
    `libslang-compiler` it contains SPIRV-Headers (https://github.com/KhronosGroup/SPIRV-Headers, MIT-style Khronos license), miniz
    (MIT), lz4 (BSD-2-Clause), fast_float (MIT / Apache-2.0) and cmark-gfm (BSD-2-Clause). No `slang-glslang`, as on the desktop.
    The same file ships opt-in (#1114) as the release assets `sharplight-c-<version>-linux-bionic-<arch>-slang.tar.gz` and the NuGet
    package `Sharplight.Native.KernelCompiler.Android`; the default Android packages stay the library alone.
- **NVIDIA CUDA redistributables** (linux-x64 and win-x64 release archives only, #1120; not in the `Sharplight.Native` NuGet package, where
  the `Sharplight.Cuda.Runtime` package brings the same files): NVIDIA's runtime compiler NVRTC (`libnvrtc.so.13`,
  `libnvrtc-builtins.so.13.0` / `nvrtc64_130_0.dll`, `nvrtc-builtins64_130.dll`, component "NVIDIA Runtime Compilation Library",
  `cuda_nvrtc` 13.0.88) and the CUDA floating-point type headers (`cuda_fp16.h`, `cuda_fp16.hpp`, `cuda_bf16.h`, `cuda_bf16.hpp`,
  `cuda_fp8.h`, `cuda_fp8.hpp`, component "CUDA Floating Point Type Headers", `cuda_cudart` 13.0.96), CUDA 13.0 Update 2:
  - Copyright: NVIDIA Corporation
  - License: NVIDIA CUDA Toolkit End User License Agreement (`licenses/LICENSE-NVIDIA-CUDA.txt`, the license file of the archives they
    come from); redistributed unmodified as distributable files of its Attachment A (section 2.2, "Distribution"). They may only be used
    by applications built on Sharplight (section 1.1.2, "Distribution Requirements").
  - The NVIDIA driver (`libcuda.so.1`, `nvcuda.dll`) is not included: it comes with the driver installation.
