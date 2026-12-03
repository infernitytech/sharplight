# Third-party notices

The Sharplight C API package (`sharplight-c-<version>-<rid>` archives and the `Sharplight.Native` NuGet package) contains:

- **Sharplight** (`libSharplight.Native.*` / `Sharplight.Native.dll`, `include/sharplight.h`): MIT License, `LICENSE`.
- **.NET runtime and libraries** (compiled into the Sharplight library by NativeAOT: the runtime, the base class library,
  Microsoft.Extensions.*): Copyright (c) .NET Foundation and Contributors, MIT License, https://github.com/dotnet/runtime.
- **Slang** (`libslang-compiler.*` / `slang-compiler.dll`, `libslang-glslang.*` / `slang-glslang.dll`), redistributed unmodified from the
  `SlangShaderSharp` NuGet package (version in `Directory.Packages.props` of the Sharplight repository):
  - Project: https://github.com/shader-slang/slang
  - Copyright: the Slang project authors
  - License: Apache License 2.0 with LLVM Exceptions (`licenses/Apache-2.0-WITH-LLVM-exception.txt`)
  - `slang-glslang` contains glslang (https://github.com/KhronosGroup/glslang, BSD-3-Clause, BSD-2-Clause, MIT and Apache-2.0 parts,
    listed in its `LICENSE.txt`) and SPIRV-Tools (https://github.com/KhronosGroup/SPIRV-Tools, Apache-2.0).
  - Android packages (`linux-bionic-*`) hold Slang only when built with `SLANG_BIONIC_DIR` (#849): `libslang-compiler.so`, built
    unmodified from Slang's source tag of the same version with the Android NDK (`tools/android-check/build-slang.sh` of the
    Sharplight repository; the NDK's libc++, Apache-2.0 with LLVM Exceptions, linked statically). Like the desktop
    `libslang-compiler` it contains SPIRV-Headers (https://github.com/KhronosGroup/SPIRV-Headers, MIT-style Khronos license), miniz
    (MIT), lz4 (BSD-2-Clause), fast_float (MIT / Apache-2.0) and cmark-gfm (BSD-2-Clause). No `slang-glslang`: the desktop's
    `libslang-glslang` is not loaded either (#849, docs/android.md "Vulkan kernels on the device").
