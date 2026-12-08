# Third-party notices: Sharplight.WebGpu.Runtime

This package contains wgpu-native (https://github.com/gfx-rs/wgpu-native), the `webgpu.h` implementation of the gfx-rs project,
redistributed unmodified from its GitHub release `v29.0.0.0` under the MIT License or the Apache License 2.0 at your option
(`LICENSE-wgpu-native-MIT.txt`, `LICENSE-wgpu-native-APACHE.txt`; Copyright (c) 2021 The gfx-rs developers).

| File | Runtime | Release asset |
| --- | --- | --- |
| `libwgpu_native.so` | linux-x64 | `wgpu-linux-x86_64-release.zip` |
| `libwgpu_native.so` | linux-arm64 | `wgpu-linux-aarch64-release.zip` |
| `wgpu_native.dll` | win-x64 | `wgpu-windows-x86_64-msvc-release.zip` |
| `libwgpu_native.dylib` | osx-arm64 | `wgpu-macos-aarch64-release.zip` |

wgpu-native statically links the Rust crates of the wgpu project (wgpu-core, wgpu-hal, naga; MIT OR Apache-2.0) and their dependencies,
which are under permissive licenses (MIT, Apache-2.0, BSD, Zlib, ISC, Unicode); their list is the `Cargo.lock` of the wgpu-native
source at the tag above.
