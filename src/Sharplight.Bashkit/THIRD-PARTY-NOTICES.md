# Third-party notices

This package redistributes **bashkit** unmodified: `runtimes/<rid>/native/libbashkit.so` / `libbashkit.dylib` / `bashkit.dll` are the
`lib/` files of the `bashkit-capi-<target>` archives of the pinned everruns/bashkit release (the version and the SHA-256 of every
archive are in `Sharplight.Bashkit.csproj`).

- Project: https://github.com/everruns/bashkit (https://bashkit.sh/)
- Copyright: (c) 2024-2026 Everruns
- License: MIT (`licenses/bashkit/LICENSE` and `licenses/bashkit/NOTICE` in this package; copied to `licenses/bashkit/` of an application's output, next to this file)

The library contains third-party code under the MIT, Apache-2.0 and Lucent Public licenses; their texts and what they cover are in
`licenses/bashkit/THIRD_PARTY_LICENSES/` (copied from the release archive).

The managed binding (`Sharplight.Bashkit.dll`) is part of Sharplight and MIT licensed.
