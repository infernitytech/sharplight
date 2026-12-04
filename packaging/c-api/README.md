# Sharplight C API

Sharplight as a native library with a C header, for hosts written in C, C++, Rust or anything that calls C. No .NET runtime, JIT or ICU is
needed. The contract (versions, memory, threads, callbacks, errors, every function) is
[docs/c-api.md](https://github.com/infernitytech/sharplight/blob/main/docs/c-api.md); the functions are in `include/sharplight.h`.

| Folder | Contents |
| --- | --- |
| `include/` | `sharplight.h` |
| `lib/` | the library and Slang (which compiles the GPU kernels); linux-x64 / win-x64 also NVIDIA's NVRTC and the CUDA floating-point headers (the CUDA provider's kernel compiler); keep them together in one folder. Windows: also the import library `Sharplight.Native.lib` (link time only) |
| `licenses/`, `LICENSE`, `THIRD-PARTY-NOTICES.md` | licenses (Sharplight: MIT; NVRTC and the CUDA headers: NVIDIA's CUDA EULA, `licenses/LICENSE-NVIDIA-CUDA.txt`) |

Build a host (`chat.c`):

```sh
cc chat.c -Iinclude -Llib -lSharplight.Native -Wl,-rpath,'$ORIGIN/lib' -o chat          # Linux
cc chat.c -Iinclude -Llib -lSharplight.Native -Wl,-rpath,@executable_path/lib -o chat     # macOS
clang chat.c -Iinclude lib/Sharplight.Native.lib -o chat.exe                               # Windows: ship the DLLs next to chat.exe
```

Requirements:

- linux-x64: glibc 2.34 or newer and libstdc++ with GLIBCXX_3.4.29 (Slang; RHEL 9, Ubuntu 22.04, Debian 12 or newer), an x86-64 CPU
  with AVX2 (x86-64-v3). Vulkan drivers for GPUs; for CUDA (`cuda:N` devices) an NVIDIA driver of CUDA 13.0 or newer (R580+), no CUDA
  toolkit.
- linux-arm64: as linux-x64, on a 64-bit Arm CPU.
- osx-arm64: macOS on Apple silicon; Metal and the CPU (no Vulkan / MoltenVK). Runs under the hardened runtime without
  `com.apple.security.cs.allow-jit`: sign every Mach-O file in `lib/` with your Developer ID (`codesign --options runtime`) and notarize
  your app as usual.
- win-x64: Windows 10 or newer, an x86-64 CPU with AVX2. Vulkan drivers for GPUs; for CUDA an NVIDIA driver of CUDA 13.0 or newer.
- win-arm64: Windows 11 on Arm. Vulkan drivers for GPUs.
- linux-bionic-arm64 / linux-bionic-x64: Android 7.0 (API 24) or newer, arm64-v8a / x86_64 (x86-64-v2); the CPU only (no Slang, so no
  Vulkan kernel compiler on the device). `lib/` holds `libSharplight.Native.so` alone; put it into the app's `jniLibs/<abi>/`.

Check `sharplight_abi_version() == SHARPLIGHT_ABI_VERSION` first. Debug information is in the separate `-symbols` archive.
