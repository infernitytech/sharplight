# Sharplight kernel compiler for Android (opt-in)

Slang's shader compiler, `libslang-compiler.so`, built for Android (bionic, API 28+) from Slang's source tag of the version Sharplight
uses, with the Android NDK (`tools/android-check/build-slang.sh` of the Sharplight repository). With it next to the Sharplight library,
the Vulkan provider compiles GPU kernels on the device; without it, Vulkan on Android runs only models precompiled for the GPU's class
(`sharplight-convert precompile x.slm --profile vulkan:android-*`). It is opt-in because it adds ~26 MB (arm64-v8a) / ~30 MB (x86_64) per
ABI (12-13 MB compressed in an APK). Details: [docs/android.md](https://github.com/infernitytech/sharplight/blob/main/docs/android.md)
"Slang built for Android".

| Shipped as | Contents |
| --- | --- |
| NuGet package `Sharplight.Native.KernelCompiler.Android` | `runtimes/linux-bionic-arm64/native/libslang-compiler.so`, `runtimes/linux-bionic-x64/native/libslang-compiler.so` |
| release assets `sharplight-c-<version>-linux-bionic-<arch>-slang.tar.gz` | `lib/libslang-compiler.so`, `BUILD-INFO.txt`, `licenses/`, `THIRD-PARTY-NOTICES.md` |

- **.NET for Android apps** (Sharplight.Vulkan): reference this package next to Sharplight.Vulkan. `android-<arch>` resolves to its
  `linux-bionic-<arch>` folder; Sharplight.Shaders drops SlangShaderSharp's glibc libraries (which cannot load on Android) from android-*
  builds, so this file is the APK's `libslang-compiler.so`.
- **C API** (`Sharplight.Native`): NuGet adds this file next to `libSharplight.Native.so`. With the archives, copy `lib/libslang-compiler.so`
  next to `libSharplight.Native.so` (`jniLibs/<abi>/`).

Requirements: Android 9 (API 28) or newer (Slang calls `posix_spawn`); on older devices the library does not load and the Vulkan provider
reports the kernel compiler unavailable. The library needs only `libc`, `libm` and `libdl`. License: Apache License 2.0 with LLVM
Exceptions (Slang; `licenses/`, `THIRD-PARTY-NOTICES.md`).
