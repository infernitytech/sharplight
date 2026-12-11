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
| `model.chat(request[, on_text])`, `stream(request)`, `chat_spoken(request, on_audio[, on_text])`, `warm_up(prefix)` | chat: messages with text / image / audio / video parts (an image's token budget: `ChatPart::image_file("page.png").with_detail(ImageDetail::low)` / `.with_max_tokens(512)`; the bound and the default budget are `ModelOptions::image_tokens` / `default_image_tokens`), tool calls, tools, tool choice, JSON schema or object, thinking, seed, sampling, penalties, logit bias, stop strings, timeout, voice |
| `model.transcribe(audio, options)` | speech recognition (task `"speech-recognition"`) |
| `model.transcribe_live(options)` → `LiveTranscription` | live transcription: `push` audio as it arrives, updates to `on_update` (engine thread) or `poll()`, `finish()` |
| `model.converse(options)` → `SpeechConversation` | spoken conversations (Moshi, Qwen2.5-Omni, MiniCPM-o): `push` the user's audio, the reply's text / audio to callbacks or `poll()` |
| `model.embed`, `rerank`, `classify_text`, `synthesize_speech` | text embeddings, reranking, text classification, speech synthesis |
| `embed_multi_vector`, `embed_sparse`, `classify_zero_shot`, `classify_tokens`, `extract_entities`, `score_spans`, `decide` | the other text tasks |
| `forecast` | time series |
| `create_voice_activity_stream` → `VoiceActivityStream` (move-only: `push`, `flush`, `reset`, `frame_count`, `info`) | streaming voice activity |
| `detect_voice`, `embed_audio`, `embed_audio_text`, `classify_audio`, `identify_language`, `separate_audio`, `encode_audio` / `decode_audio`, `generate_music`, `generate_audio` | audio tasks |
| `classify_image`, `embed_images`, `embed_image_texts`, `detect_objects`, `estimate_depth`, `segment_image`, `encode_image` → `EncodedImage`, `segment_semantic`, `recognize_text`, `upscale_image` | vision (`Image`: packed 8-bit RGB / RGBA / BGRA / gray pixels) |
| `generate_image`, `generate_video`, `enhance_video`, `generate_mesh` and their `*_info()` | image / video / 3D generation and video enhancement, with progress and previews |
| `embed_into`, `embed_multi_vector_into`, `embed_audio_into`, `synthesize_speech_into` + `Output` | write the large float array straight into a `std::vector`, a buffer of yours or one a callback returns |
| `Cancellation` | cancels loads and requests it is passed to; any thread, also from a callback |
| `read_wav`, `parse_wav`, `encode_wav`, `write_wav` | WAV files (PCM 8 / 16 / 24 / 32 bit and float in; 16-bit PCM or float out) |

Every C API function is wrapped; `engine.handle()` / `model.handle()` give the C handles for anything else.

Rules:

- **Errors** are `sharplight::Error` (`status()`, `what()`), thrown by every call that fails, also for a string with a NUL character before the call.
- **Handles** (`Engine`, `Model`, `Cancellation`) are shared: copies refer to the same object, which is released with the last copy. A model
  keeps its engine alive. Every member may be called from any thread at the same time; concurrent chats run one per slot (an
  independent session; one slot by default) and the rest wait in order.
- **Callbacks** run one at a time on the calling thread (progress: on engine threads; sessions: their callbacks on an engine thread). What they receive is borrowed: copy what you keep.
  An exception thrown in a callback skips its later calls and is rethrown once the C call returned (it does not stop the call: cancel a
  `Cancellation` for that). A log callback's exceptions are swallowed. Callbacks must not call the engine (only `Cancellation::cancel`).
- **Results** are copied into value types; nothing points into the library's memory.
- **Sessions** (`LiveTranscription`, `SpeechConversation`) are move-only and keep their model alive. Their callbacks run on an engine thread
  while you push; an exception thrown there stops the session and `finish()` rethrows it. Destroying an unfinished session stops it at once.

```cpp
sharplight::LiveTranscriptionOptions options;
options.language = "en";
options.on_update = [](const sharplight::TranscriptUpdate &u) { if (u.is_final()) std::cout << u.text << std::flush; };
sharplight::LiveTranscription live = recognizer.transcribe_live(options);
for (const sharplight::Audio &piece : microphone_pieces) live.push(piece);   // returns at once
std::string transcript = live.finish();                                       // waits for the rest
```
- **At process exit** handles still alive in static objects are not released (the library's runtime has already detached the main thread, and
  a call then would abort the process); the operating system frees them.
