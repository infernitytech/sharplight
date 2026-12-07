# Sharplight for C++

C++ bindings of [Sharplight](https://github.com/infernitytech/sharplight), an inference engine for LLMs, speech recognition and
synthesis, embeddings, reranking, classification and more, on CUDA, Vulkan, Metal and the CPU. Header-only C++17 over Sharplight's C API,
the NativeAOT library `Sharplight.Native` (no .NET runtime needed): RAII handles, exceptions, `std::function` callbacks, value types.

```cpp
#include <sharplight/sharplight.hpp>
#include <iostream>

int main() {
    sharplight::Engine engine;                                              // storage: <cache folder>/sharplight/cpp
    sharplight::Model model = engine.load_model(sharplight::ModelOptions("SmolLM2-135M-Instruct-Q8_0.gguf")); // device "auto"

    sharplight::ChatRequest request = sharplight::ChatRequest::user("What is the capital of France?");
    request.max_tokens = 64;
    std::cout << model.chat(request).text << "\n";

    // Streamed: a callback on the calling thread ...
    model.chat(request, [](std::string_view piece) { std::cout << piece << std::flush; });
    // ... or a stream read piece by piece (destroying it early cancels the request).
    for (const std::string &piece : model.stream(request)) {
        std::cout << piece << std::flush;
    }
}
```

Models are GGUF files or Sharplight `.slm` packages (other formats: convert them once with the `sharplight convert` CLI).

## Getting the library

Take a C API package (the release asset `sharplight-c-<version>-<rid>`: `include/sharplight.h`, these headers in `include/sharplight/`,
`lib/` and a CMake config in `lib/cmake/Sharplight/`), the `Sharplight.Native` NuGet package (`build/native/include/` with these headers,
`runtimes/<rid>/native/`), or build it:

```sh
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out   # linux-arm64, osx-arm64, win-x64, win-arm64
```

Ship everything of `lib/` next to your executable (Slang, NVRTC and its headers are found next to the library).

## Building

CMake (3.16+) with the package alone, no checkout needed:

```cmake
list(APPEND CMAKE_PREFIX_PATH /opt/sharplight-c-0.6.0-linux-x64)   # or -DSharplight_DIR=<package>/lib/cmake/Sharplight
find_package(Sharplight 0.6 REQUIRED)                               # targets sharplight::cpp and sharplight::native (C)
target_link_libraries(app PRIVATE sharplight::cpp)
sharplight_copy_runtime(app)                                        # lib/ next to the executable (Windows needs the DLLs there)
```

Or from a checkout of this repository: add this folder and link `sharplight::cpp`; `SHARPLIGHT_ROOT` names the unpacked package (or `SHARPLIGHT_LIBRARY` the folder
with the library, the header then comes from this repository).

```cmake
set(SHARPLIGHT_ROOT /opt/sharplight-c-0.6.0-linux-x64)
add_subdirectory(sharplight/bindings/cpp)          # or FetchContent
target_link_libraries(app PRIVATE sharplight::cpp)
```

Without CMake: put `include/` of this folder and the package's `include/` on the include path and link the library
(`-lSharplight.Native`, on Windows `Sharplight.Native.lib`), e.g.
`c++ -std=c++17 -I bindings/cpp/include -I $PKG/include app.cpp -L $PKG/lib -lSharplight.Native -Wl,-rpath,'$ORIGIN'`.

## The API

| C++ | What it does |
| --- | --- |
| `Engine(EngineOptions)` | storage root, providers, log level, `on_log`, process-wide settings; `devices()`, `select_device()`, `restart_required()`, `plan_fit()`, `precompile()` |
| `engine.create_model(ModelOptions)` / `load_model(...)` | a model: path, task, device, KV type, projector, context, slots, CPU offload |
| `Model` | `load(LoadOptions)` (progress, cancellation), `unload()`, `info()`, `load_statistics()`, `task_info()` |
| `model.chat(request[, on_text])`, `stream(request)`, `chat_spoken(request, on_audio[, on_text])`, `warm_up(prefix)` | chat: messages with text / image / audio parts, tool calls, tools, tool choice, JSON schema or object, thinking, seed, sampling, penalties, logit bias, stop strings, timeout, voice |
| `model.transcribe(audio, options)` | speech recognition (task `"speech-recognition"`) |
| `model.embed`, `rerank`, `classify_text`, `synthesize_speech` | text embeddings, reranking, text classification, speech synthesis |
| `Cancellation` | cancels loads and requests it is passed to; any thread, also from a callback |
| `read_wav`, `parse_wav`, `encode_wav`, `write_wav` | WAV files (PCM 8 / 16 / 24 / 32 bit and float in; 16-bit PCM or float out) |

The other C API functions (live transcription, speech conversations, video parts, images, vision, generation, audio tasks, the other text
tasks, output allocators) are not wrapped yet; call them through `sharplight.h` with `engine.handle()` / `model.handle()`.

Rules:

- **Errors** are `sharplight::Error` (`status()`, `what()`), thrown by every call that fails, also for a string with a NUL character before the call.
- **Handles** (`Engine`, `Model`, `Cancellation`) are shared: copies refer to the same object, which is released with the last copy. A model
  keeps its engine alive. Every member may be called from any thread at the same time; concurrent chats are batched over the model's slots.
- **Callbacks** run one at a time on the calling thread (progress: on engine threads). What they receive is borrowed: copy what you keep.
  An exception thrown in a callback skips its later calls and is rethrown once the C call returned (it does not stop the call: cancel a
  `Cancellation` for that). A log callback's exceptions are swallowed. Callbacks must not call the engine (only `Cancellation::cancel`).
- **Results** are copied into value types; nothing points into the library's memory.
- **At process exit** handles still alive in static objects are not released (the library's runtime has already detached the main thread, and
  a call then would abort the process); the operating system frees them.
