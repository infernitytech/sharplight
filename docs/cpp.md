# C++

`bindings/cpp` (#2090, #2116) holds the C++ bindings of the [C API](c-api.md), the NativeAOT library `Sharplight.Native`: header-only C++17 in
`include/sharplight/`, a CMake target `sharplight::cpp`, tests and an example. The folder's [README](../bindings/cpp/README.md) is the user
guide; this page is the maintainer's view.

| Header | Contents |
| --- | --- |
| `sharplight.hpp` | includes the others |
| `error.hpp` | `Status`, `Error`, `status_name` |
| `detail.hpp` | internals: `check` (status + message → `Error`), `Owned` (`sharplight_free`), `field` (reads below `struct_size`), `at` (strided arrays), string arguments, `flag`, `CallbackGuard`, the process-exit flag |
| `output.hpp` | `Output` (a caller's `std::vector` / buffer / callback for one float array), `detail::Buffers` (the per-call allocator that places large arrays in the result's vectors) |
| `image.hpp` | `PixelFormat`, `Image` (packed rows; `copy_of` takes a stride), `detail::image_arg` / `image_result` |
| `engine.hpp` | versions, `Cancellation`, `EngineOptions`, `Engine`, devices, plan-fit, precompile, `ModelOptions`, model state / statistics / task info types |
| `chat.hpp` | `Audio`, `AudioChunk`, `ChatPart` (text / image / audio / video; `ImageDetail` and `max_tokens`, an image's token budget, #2704), `ChatMessage`, `Tool`, `ToolChoice`, `ChatRequest`, `ChatResult`, the C request builder (`detail::ChatCall`) |
| `tasks.hpp` | options and results of transcription, embeddings, reranking, text classification, speech synthesis |
| `text_tasks.hpp` | multi-vector and sparse embeddings, zero-shot and token classification, entities, span scoring, decisions |
| `time_series.hpp` | forecasts |
| `audio_tasks.hpp` | voice activity, audio embeddings / classification, separation, codec, music and audio generation |
| `vision.hpp` | image classification / embeddings, detection, depth, segmentation (`EncodedImage`), semantic segmentation, OCR, upscaling |
| `generation.hpp` | image / video / 3D generation, video enhancement, their `*_info` queries, `GenerationProgress` |
| `sessions.hpp` | `LiveTranscription`, `SpeechConversation` |
| `model.hpp` | `Model` (load, unload, info, chat, warm-up, tasks: the area headers' calls as members), `Engine::create_model` / `load_model` |
| `stream.hpp` | `ChatStream` (`Model::stream`) |
| `wav.hpp` | WAV reading and writing |

## Coverage

The whole C API, like the Rust crate ([rust.md](rust.md) "Coverage"): engine, devices, plan-fit, precompile, log callback; model load
with progress and cancellation, unload, info, load statistics, task info; chat (text / image / audio / video parts, replayed tool calls,
tools, tool choice, JSON schema / object, thinking, seed, sampling, penalties, logit bias, stop strings, timeout), streaming (callback and
`ChatStream`), spoken answers, warm-up; transcription, live transcription, speech conversations; embeddings (also multi-vector and sparse),
reranking, text / zero-shot / token classification, entities, span scoring, decisions, speech synthesis; time series; voice activity, audio
embeddings and classification, separation, codec, music and audio generation; vision (classification, embeddings, detection, depth,
promptable and semantic segmentation, OCR, upscaling); image / video / 3D generation and video enhancement; output buffers; WAV helpers.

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
- **Sessions** (`LiveTranscription`, `SpeechConversation`) are move-only RAII objects: their callbacks run on engine threads, so the state
  they share with the session (texts, the event queue for `poll()`, a callback's exception) is behind a mutex. A callback's exception
  skips its later callbacks, cancels the session when it has its own cancellation (never one passed in the options: it may serve other
  calls) and `finish()` rethrows it. Destroying an unfinished session cancels its own cancellation and finishes it, so with a caller's
  cancellation the destructor waits like `finish()` (a full-duplex model listens for `listen_after_ms`); the callbacks' state is destroyed
  after the handle, and left alive at process exit, when the handle is not finished. Sessions keep the model
  alive (`std::shared_ptr<void>` of the model state), as `EncodedImage` does.
- **Output buffers.** Calls with large results pass a per-call `detail::Buffers` allocator: the library writes pixels, frames, samples,
  embeddings and maps into vectors the result then takes over (no copy; arrays of another element type than bytes / floats / doubles, e.g.
  `int32` class maps or mesh indices, are copied once). The allocator is passed on every such call, as in the Rust crate, so these calls need a library with the
  `output` fields (#1518, before 0.6); an older one refuses them with `Status::invalid_argument`. `Output` hands one float array to the caller's memory (`*_into` overloads); its
  refusal (too small, a throwing callback) replaces the call's `Status::out_of_memory`.
- **Area headers** hold their value types and the calls as `detail::` functions on a `sharplight_model *`; the `Model` members are
  forwarders in model.hpp (one block per area), so model.hpp stays the one place that lists the API.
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

Measured on the Mac mini (Apple M6, Apple clang 21, 2026-12-07), library built from 8692e292 (#2116): 67 passed, 7 skipped on the CPU with
Qwen3-0.6B Q4_K_M as chat / embedding model, nli-deberta-v3-xsmall as classifier, whisper-tiny on jfk.wav, pocket-tts, the `.slm` text-task
models of `models/text-task-session-slm-issue-2104.tar.gz`, the vision models of `models/vision-slm-issue-2105.tar.gz` and the tiny task
models of `models/python-task-models-issue-2046.tar.gz` (artifact store; extract into `~/models`). Skipped for lack of a model: audio
embeddings, separation, music generation, OCR, upscaling, video enhancement, 3D generation. The headers compile without warnings at
`-std=c++17`, `c++20` and `c++23` with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, and on their own.
On linux-x64 (#2117, 2026-12-07, library built from 0560bc05 and packaged with `package.sh`): GCC 13.3 and clang 22.1 at `c++17` / `c++20` /
`c++23` without warnings; `ci-test.sh` with each compiler (checkout and package modes) 33 passed, 2 skipped (classifier, speech synthesis)
with SmolLM2-135M Q8_0 and whisper-tiny.en (first part only). Part 2 on linux-x64 (fedora-ws, GCC 16.1, 2026-12-07, library
published from the #2116 branch after merging #2117): `test.sh` 67 passed, 7 skipped (the same seven), with the default `~/models` paths
and nli-deberta-v3-xsmall as classifier; the tests, examples and each header compile without warnings at `c++17` / `c++20` / `c++23`. The headers' Windows branches compile with clang for x86_64-windows-gnu; MSVC
itself first runs in CI.

