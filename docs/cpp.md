# C++

`bindings/cpp` (#2090) holds the C++ bindings of the [C API](c-api.md), the NativeAOT library `Sharplight.Native`: header-only C++17 in
`include/sharplight/`, a CMake target `sharplight::cpp`, tests and an example. The folder's [README](../bindings/cpp/README.md) is the user
guide; this page is the maintainer's view.

| Header | Contents |
| --- | --- |
| `sharplight.hpp` | includes the others |
| `error.hpp` | `Status`, `Error`, `status_name` |
| `detail.hpp` | internals: `check` (status + message → `Error`), `Owned` (`sharplight_free`), `field` (reads below `struct_size`), `at` (strided arrays), string arguments, `CallbackGuard`, the process-exit flag |
| `engine.hpp` | versions, `Cancellation`, `EngineOptions`, `Engine`, devices, plan-fit, precompile, `ModelOptions`, model state / statistics / task info types |
| `chat.hpp` | `Audio`, `AudioChunk`, `ChatPart`, `ChatMessage`, `Tool`, `ToolChoice`, `ChatRequest`, `ChatResult`, the C request builder (`detail::ChatCall`) |
| `tasks.hpp` | options and results of transcription, embeddings, reranking, text classification, speech synthesis |
| `model.hpp` | `Model` (load, unload, info, chat, warm-up, tasks), `Engine::create_model` / `load_model` |
| `stream.hpp` | `ChatStream` (`Model::stream`) |
| `wav.hpp` | WAV reading and writing |

## Coverage

The same as the Rust crate's first part ([rust.md](rust.md) "Coverage"): engine, devices, plan-fit, precompile, log callback; model load
with progress and cancellation, unload, info, load statistics, task info; chat (text / image / audio parts, replayed tool calls, tools,
tool choice, JSON schema / object, thinking, seed, sampling, penalties, logit bias, stop strings, timeout), streaming (callback and
`ChatStream`), spoken answers, warm-up; transcription, embeddings, reranking, text classification, speech synthesis; WAV helpers.

Not wrapped yet (call `sharplight.h` with `Engine::handle()` / `Model::handle()`): live transcription and speech conversations, video chat
parts, output allocators, the other text tasks (multi-vector / sparse embeddings, zero-shot, token classification, entities, span scoring,
decisions), time series, audio tasks, vision, image / video / 3D generation. Follow-up: #2116 (the rest of the C API).

## Design

- **Linked, not loaded.** Unlike the Rust crates (run-time loading), the C++ bindings link `Sharplight.Native` like any C library: the
  header's `SHARPLIGHT_API` is `dllimport` on Windows, and C++ consumers expect a link dependency. `bindings/cpp/CMakeLists.txt` finds the
  library through `SHARPLIGHT_ROOT` (an unpacked C API package) or `SHARPLIGHT_LIBRARY` (its folder, as for Python and Rust); on Windows
  `find_library` finds the import library `lib/Sharplight.Native.lib` and the DLL next to it.
- **Shipped in the C API package** (#2117): `include/sharplight/*.hpp` beside `sharplight.h`, and a CMake package config
  `lib/cmake/Sharplight/SharplightConfig.cmake` (source: `bindings/cpp/cmake/`, copied by `packaging/c-api/package.sh`, which writes
  `SharplightConfigVersion.cmake` from `SharplightConfigVersion.cmake.in`: the release's major.minor.patch, a request matches the same
  major.minor at or below it). `find_package(Sharplight)` gives the imported targets `sharplight::native` (SHARED IMPORTED; Windows
  `IMPORTED_IMPLIB`; Linux / Android `IMPORTED_NO_SONAME`, since the library has no SONAME and linking it by path would record the absolute path
  in `DT_NEEDED`) and `sharplight::cpp`, plus `sharplight_copy_runtime(target)` (`lib/` without import libraries next to the target, a
  global property so it works from any directory). The NuGet package `Sharplight.Native` carries the headers in `build/native/include/sharplight/`.
  The checkout's CMakeLists defines the same targets and function, so tests and examples build the same way in both modes.
- **Header-only.** No compiled part, so no ABI of its own: the bindings compile into the host with its compiler and standard library. Every
  function is `inline`; C callbacks are `inline` trampolines with `SHARPLIGHT_CALL`.
- **Handles** are `std::shared_ptr`s of small state objects: `Engine` (engine handle + log callback, which the C library calls until
  destroy), `Model` (model handle + the engine's state, so the engine is destroyed after its last model), `Cancellation`. Copies share.
- **Results are copied** into value types, and the C result is released at once (`detail::Owned`). Fields beyond a library's
  `struct_size` read as their default (`detail::field`); strided arrays go through `detail::at` or the header's `*_at` helpers.
- **Callbacks** are `std::function`s. Text, audio and progress trampolines run them through `detail::CallbackGuard`: an exception is caught
  (callbacks must not unwind into the library), the callback's later calls are skipped, and the exception is rethrown after the C call
  returned (it wins over the call's own status). The log callback's exceptions are swallowed.
- **Strings** are UTF-8 `std::string`s; one with a NUL is `Status::invalid_argument` before the call (`detail::arg`).
- **Streams.** `ChatStream` runs `Model::chat` on a worker thread with its own `Cancellation` and hands pieces over a mutex / condition
  variable queue; `finish()` joins and returns the result or rethrows; destroying it before the end cancels and joins.
- **Process exit.** NativeAOT detaches the main thread when its `thread_local` objects are destroyed, which is before static destructors
  run; a call into the library after that aborts (`RhFailFast` in `ThreadStore::AttachCurrentThread`, seen on osx-arm64 with an engine in a
  function-local static). `detail::watch_main_thread` puts a `thread_local` sentinel on the main thread during static initialization; when it
  is destroyed, the destructors of `Engine` / `Model` / `Cancellation` state skip their release calls.

## Development and tests

```sh
dotnet publish src/Sharplight.Native -c Release -r osx-arm64 -o out
export SHARPLIGHT_LIBRARY=$PWD/out
bindings/cpp/tools/test.sh                 # c++ -std=c++17 -Werror ...: tests/library_tests.cpp and examples/chat.cpp, then the tests
# or CMake: cmake -S bindings/cpp -B build && cmake --build build && (cd build && ctest --output-on-failure)
# against a release package: SHARPLIGHT_ROOT=<package> cmake ...; -DSHARPLIGHT_CPP_FROM_PACKAGE=ON takes the package's headers and config
bindings/cpp/tools/ci-test.sh <package>     # what CI runs: every compiler of the platform, then the package mode
```

CI (#2117): c-api.yml's build job runs `bindings/cpp/tools/ci-test.sh` against each runtime's package after its smoke tests (step "C++
bindings", annotation `aot-step <rid> cpp`): GCC 13 and Clang 18 on linux-x64 / linux-arm64, Apple clang on osx-arm64, MSVC (`/W4 /WX
/permissive- /utf-8`, Visual Studio generator, DLLs copied next to the tests) on win-x64 / win-arm64, each configuring the checkout with
`SHARPLIGHT_ROOT=<package>` and then once with `SHARPLIGHT_CPP_FROM_PACKAGE=ON`; the smoke model SmolLM2-135M-Instruct Q8_0 and
whisper-tiny.en on the CPU (speech synthesis and classification skip). Warning rules the headers follow for GCC / MSVC: constructor
parameters never share a member's name (GCC `-Wshadow`, MSVC C4458; `role_`), flags are built with `detail::flag(on, SHARPLIGHT_X)` instead of
`on ? SHARPLIGHT_X : 0u` (enum / int conditional, GCC `-Wextra`), environment variables through `detail::env` (`std::getenv` is C4996 on
MSVC), and no deprecated CRT calls (`fopen`, `strcpy`, ...).

Models: the `SHARPLIGHT_TEST_*` variables of the Rust tests (header of `tests/library_tests.cpp`; default `~/models` paths, missing ones
skip; `SHARPLIGHT_TEST_DEVICE`, default `cpu`). `sharplight_tests <filter>` runs the tests whose name contains the filter.

Measured on the Mac mini (Apple M6, Apple clang 21, 2026-12-07), library built from 93f066cb: 34 passed, 1 skipped (speech synthesis, no
pocket-tts on the machine) on the CPU with Qwen3-0.6B Q4_K_M as chat / embedding / reranking model, nli-deberta-v3-xsmall as classifier
and canary-1b-v2 Q8_0 transcribing jfk.wav; 32 passed, 3 skipped (no classifier / recognizer set) with `SHARPLIGHT_TEST_DEVICE=metal`. The
headers compile without warnings at `-std=c++17`, `c++20` and `c++23` with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, and on their own.
On linux-x64 (#2117, 2026-12-07, library built from 0560bc05 and packaged with `package.sh`): GCC 13.3 and clang 22.1 at `c++17` / `c++20` /
`c++23` without warnings; `ci-test.sh` with each compiler (checkout and package modes) 33 passed, 2 skipped (classifier, speech synthesis)
with SmolLM2-135M Q8_0 and whisper-tiny.en. The headers' Windows branches compile with clang for x86_64-windows-gnu; MSVC itself first runs in CI.
