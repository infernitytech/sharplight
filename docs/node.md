# Node.js, Bun and Deno

`bindings/node` (#2091) holds the server-side JavaScript bindings (Node.js; Bun and Deno since #2094) of the [C API](c-api.md), the NativeAOT library
`Sharplight.Native`: the npm package `sharplight`, ES modules with TypeScript types, over [koffi](https://koffi.dev) (an FFI with prebuilt
binaries: no compiler and no node-gyp step for users). The package's [README](../bindings/node/README.md) is the user guide (also the npm
page); this page is the maintainer's view.

| File | Contents |
| --- | --- |
| `lib/koffi-addon-bun.js`, `lib/koffi-addon.js` | the `#koffi-addon` import (package.json `imports`, imported by `lib/native.js` before koffi): under Bun literal requires of koffi's `.node` files so `bun build` embeds them (#2123); elsewhere empty |
| `lib/native.js` | the library lookup and ABI check, the struct layouts (koffi structs named as in `sharplight.h`, `STRUCTS`), the function prototypes, `callSync` / `callAsync`, `read` (fields below `struct_size`), `Arena` (argument memory) |
| `lib/engine.js` | `Engine`: create (storage root, providers, log level, `onLog`, the process-wide settings), devices, select, restart-required, plan-fit, precompile, create / load models, close |
| `lib/model.js` | `Model`: load (progress, `AbortSignal`), unload, info, load statistics, task info, chat / warm-up / stream, the tasks, close |
| `lib/chat.js` | chat requests (messages with text / image / audio / video parts, replayed tool calls, tools, tool choice, JSON schema / object, thinking, sampling, penalties, logit bias, stop strings, timeout, spoken answers), results, `ChatStream` |
| `lib/tasks.js` | transcription, embeddings, reranking, text classification, speech synthesis |
| `lib/call.js` | what the task modules share: `run` (one C call with its `Arena`, cancellation and `Output`), argument checks, enum names, embedding / label / classification results |
| `lib/sessions.js` | `LiveTranscription`, `SpeechConversation` (#2118) |
| `lib/text-tasks.js` | multi-vector and sparse embeddings, zero-shot and token classification, entities, span scoring, decisions, time series (#2118) |
| `lib/vision.js` | image classification / embeddings, detection, depth, segmentation (`EncodedImage`), semantic segmentation, OCR, upscaling (#2118) |
| `lib/generation.js` | image / video / 3D generation and video enhancement with their info calls, generation progress and previews (#2118) |
| `lib/audio-tasks.js` | voice activity, audio embeddings / tagging, separation, codecs, music and audio generation (#2118) |
| `lib/images.js`, `lib/audio.js` | image arguments / results (`sharplight_image`), audio arguments |
| `lib/output.js` | `Output`: the `sharplight_output_allocator` of one call |
| `lib/cancel.js` | `AbortSignal` → `sharplight_cancellation` for one call |
| `tools/build-packages.js`, `ci-test.sh`, `publish.sh` | the npm packages: build, CI test, publish ("Packages" below) |
| `lib/wav.js` | `readWav`, `parseWav`, `encodeWav`, `writeWav` (`node:fs`, which Bun and Deno provide) |
| `index.d.ts` | the types (checked by `test/types`, strict `tsc` and `deno check`; `index.js` names it in `@ts-self-types` for Deno) |

## Coverage

| Node.js | C API |
| --- | --- |
| `loadLibrary`, `version`, `abiVersion`, `libraryAvailable` | `sharplight_abi_version`, `_version` |
| `Engine.create(options)`, `close()` | `sharplight_engine_create` / `_destroy` |
| `devices`, `selectDevice`, `restartRequired`, `planFit`, `precompile` | `sharplight_engine_get_devices`, `_select_device`, `_get_restart_required`, `_plan_fit`, `_precompile` |
| `createModel` / `loadModel`, `Model.load`, `unload`, `info`, `loadStatistics`, `taskInfo`, `close` | `sharplight_model_*` |
| `Model.chat` (`onText`, `onAudio`), `stream`, `warmUp` | `sharplight_model_chat`, `_warm_up` |
| `transcribe`, `embed`, `rerank`, `classifyText`, `synthesizeSpeech` | `sharplight_model_transcribe`, `_embed`, `_rerank`, `_classify_text`, `_synthesize_speech` |
| `signal` (an `AbortSignal`) on loads, precompile, chat, tasks and sessions | `sharplight_cancellation_*` |
| `transcribeLive` → `LiveTranscription` (`push`, `finish`, `cancel`, `onUpdate` / async iteration) | `sharplight_live_transcription_start` / `_push` / `_finish` |
| `converse` → `SpeechConversation` (`onText`, `onAudio` / async iteration) | `sharplight_speech_conversation_start` / `_push` / `_finish` |
| image parts `{ type: 'image', data \| path, format, detail, maxTokens }` (`imageBudget`, #2704); model options `imageTokens` / `defaultImageTokens` | `sharplight_chat_part.image_tokens`, `SHARPLIGHT_IMAGE_DETAIL_*`; `sharplight_model_options.image_tokens` / `default_image_tokens` |
| video parts `{ type: 'video', frames, fps, audio, noAudio }` | `SHARPLIGHT_PART_VIDEO`, `sharplight_chat_video`, `sharplight_image` |
| `embedMultiVector`, `embedSparse` | `sharplight_model_embed_multi_vector`, `_embed_sparse` |
| `classifyZeroShot`, `classifyTokens`, `extractEntities` | `sharplight_model_classify_zero_shot`, `_classify_tokens`, `_extract_entities` |
| `scoreSpans`, `decide` | `sharplight_model_score_spans`, `_decide` |
| `forecast` | `sharplight_model_forecast` |
| `classifyImage`, `embedImages`, `embedImageTexts` | `sharplight_model_classify_image`, `_embed_images`, `_embed_image_texts` |
| `detectObjects`, `estimateDepth`, `segmentSemantic` | `sharplight_model_detect_objects`, `_estimate_depth`, `_segment_semantic` |
| `segmentImage`, `encodeImage` → `EncodedImage` (`segment`, `size`, `close`) | `sharplight_model_segment_image`, `_encode_image`, `sharplight_segmentation_image_segment` / `_size` / `_destroy` |
| `recognizeText`, `upscaleImage` | `sharplight_model_recognize_text`, `_upscale_image` |
| `imageGenerationInfo`, `generateImage` (img2img, mask, references, controls, previews) | `sharplight_model_get_image_generation_info`, `_generate_image`, `sharplight_image_control`, `sharplight_generation_progress` |
| `videoGenerationInfo`, `generateVideo`, `videoEnhancementInfo`, `enhanceVideo` | `sharplight_model_get_video_generation_info`, `_generate_video`, `_get_video_enhancement_info`, `_enhance_video` |
| `meshGenerationInfo`, `generateMesh` (views, GLB) | `sharplight_model_get_mesh_generation_info`, `_generate_mesh`, `sharplight_mesh_view` |
| `detectVoice`, `embedAudio`, `embedAudioText`, `classifyAudio`, `identifyLanguage` (`candidates`, `topK`) | `sharplight_model_detect_voice`, `_embed_audio`, `_embed_audio_text`, `_classify_audio`, `_identify_language` |
| `createVoiceActivityStream` → `VoiceActivityStream` (`push`, `flush`, `reset`, `frameCount`, `info`, `close` / `await using`; calls run in order) | `sharplight_vad_stream_*` |
| `separateAudio`, `encodeAudio`, `decodeAudio`, `generateMusic`, `generateAudio` (`onProgress`) | `sharplight_model_separate_audio`, `_encode_audio`, `_decode_audio`, `_generate_music`, `_generate_audio`, `sharplight_audio_progress` |
| `output` on embeddings, multi-vector embeddings, speech, vision, generation and audio tasks | `sharplight_output_allocator` |

Every function of `sharplight.h` is wrapped (#2118).

## Design

- **koffi, not a node-gyp addon.** koffi ships prebuilt binaries for every platform the C API has (linux / macOS / Windows, x64 / arm64), so
  the package is plain JavaScript and builds nowhere; Python (ctypes) and Rust (libloading) load the library the same way at run time. The
  lookup order equals theirs (`loadLibrary`, `SHARPLIGHT_LIBRARY`, next to the executable / main script, the platform package, the
  system's search path); the
  library's ABI must equal `ABI_VERSION`, and every function of the header the package knows must be present.
- **Asynchronous calls.** Every call that does work runs as koffi's asynchronous call on libuv's thread pool and returns a promise, so the
  event loop keeps running. Callbacks (text, audio, progress, log) come on those threads or the engine's; koffi relays each to the main
  thread and the native thread waits for it. Hence no synchronous engine / model call from the main thread at all (a native call blocking
  the main thread while another thread waits for a relayed log callback would deadlock); only `sharplight_cancellation_create` / `_cancel` /
  `_destroy`, `sharplight_free` and the version functions are called synchronously. Cancelling is synchronous on purpose: an asynchronous
  cancel would queue behind the requests it cancels when the pool (4 threads by default, `UV_THREADPOOL_SIZE`) is full.
- **Stack.** koffi runs a native call on a stack of its own (`koffi.config` `sync_stack_size` / `async_stack_size`; 128 KiB by default for
  asynchronous calls). `lib/native.js` raises both to 16 MiB (koffi's maximum), for the .NET code of the library: only touched pages are
  committed. NativeAOT's exception handling works on that stack (the error paths of the tests throw and catch inside the library).
- **Argument memory.** Argument structs declare their pointers as `void *`; `Arena` encodes strings, arrays and structs into zeroed Node
  buffers (their memory does not move) and keeps them, and the callbacks registered for the call (`koffi.register`), until the call
  returned. koffi then copies nothing while a call runs on another thread.
- **Results are copied.** Every result is read into plain objects / typed arrays and released with `sharplight_free` at once. `read` reads
  only the fields below the library's `struct_size` (an older library leaves the newer fields `undefined`); strided arrays go through `at`.
  Enum values become strings (`'discrete_gpu'`, `'tool_calls'`, ...); 64-bit counts become numbers.
- **Errors.** A failed status becomes a `SharplightError` (`status`, the library's message; `name` `"AbortError"` for `cancelled`). A
  string with a NUL is `invalid_argument` before the call. A callback that throws is swallowed (it must not unwind into the library).
- **Sessions (#2118).** A live transcription / conversation keeps its `Arena` (options, the `on_update` / `on_text` / `on_audio`
  callbacks) and an own cancellation from start until `finish` returned: the engine calls the callbacks on its threads until then. Pushes
  and finish go through one promise chain, so pushes made without awaiting each reach the library in order. Without callbacks the events
  queue up for `for await` (they end when finish returned). A callback exception cancels the session and is finish's error (as in
  Python), unlike a request's callback, whose exception is swallowed. `model.close()` cancels and finishes the model's session first;
  `engine.close()` marks them released (the destroy releases them) and frees their memory after the destroy returned.
- **Output buffers (#2118).** `Output` (`lib/output.js`) is a `sharplight_output_allocator` per call. Every options struct with an `output`
  field gets one: without the `output` option each array goes into a new `ArrayBuffer` (the address koffi gives for it; aligned by
  over-allocating) and the result's typed array is a view of it, so no copy and no `sharplight_free` is involved; with the option the
  caller's memory is used (one typed array / `ArrayBuffer`, or a function per array). The allocate callback is relayed to the main
  thread like any other. An allocation error (too small, misaligned, a throwing function) returns NULL and the call rejects with that
  error instead of `out_of_memory`.
- **Images.** Arguments are `{ width, height, pixels, format, stride }` copied into the arena (`lib/images.js`); results copy or view
  their pixels. Entity offsets of token classification / entity extraction are converted from the library's UTF-8 bytes to UTF-16 code
  units, so `text.slice(start, end)` is the entity.
- **Struct layouts.** The structs of #2118 were generated from the header (argument structs with `void *` for every pointer, results
  with `const char *` for their strings); `test/layout.test.js` checks them like the others.
- **Lifetimes.** `Engine` tracks its models: `engine.close()` destroys them in the library and marks them closed. `close()` twice is a
  no-op; calls on a closed engine or model are `invalid_state`. Both implement `Symbol.asyncDispose`.

## Packages (#2119)

Like koffi's own split packages, the native library ships in one npm package per runtime of the C API, each listed in `sharplight`'s
`optionalDependencies` at exactly its version; npm installs only the one whose `os` / `cpu` (Linux: `libc` glibc) match:

| Runtime | npm package | Contents (the C API package's `lib/`) |
| --- | --- | --- |
| linux-x64 | `@sharplight/native-linux-x64` | library, Slang, NVRTC + CUDA headers (about 75 MB packed) |
| linux-arm64 | `@sharplight/native-linux-arm64` | library, Slang |
| osx-arm64 | `@sharplight/native-darwin-arm64` | library, Slang, `libsharplight_cpu.dylib` |
| win-x64 | `@sharplight/native-win32-x64` | library, Slang, NVRTC + CUDA headers |
| win-arm64 | `@sharplight/native-win32-arm64` | library, Slang |

Each also holds the package's `LICENSE`, `THIRD-PARTY-NOTICES.md` and `licenses/` (license `MIT AND Apache-2.0 WITH LLVM-exception`,
plus `LicenseRef-NVIDIA-CUDA` where NVRTC is in it); not the Windows import library or `lib/cmake`. The lookup (`lib/native.js`
`platformPackageLibrary`) resolves `@sharplight/native-<process.platform>-<process.arch>/package.json` with `createRequire(import.meta.url)`,
which works on Node.js, Bun and Deno, and takes its `lib/` folder; it comes after
`SHARPLIGHT_LIBRARY` and the executable / script folders (explicit placements win) and before the system's search path, as the wheel's
`sharplight/_lib` does in Python. The repository's `package.json` has no `optionalDependencies`, so `npm ci` in a checkout needs nothing
unpublished; `tools/build-packages.js main` adds them when it packs the main package.

- `node tools/build-packages.js platform <sharplight-c-VERSION-RID folder> --out DIR` → `sharplight-native-<os>-<cpu>-<version>.tgz`
  (version and runtime from the package's `VERSION` file);
- `node tools/build-packages.js main --version VERSION --out DIR` → `sharplight-<version>.tgz` (without `scripts` / `devDependencies`);
- `tools/ci-test.sh <package folder> <out>`: CI step "Node.js packages" of each runtime in `.github/workflows/c-api.yml` (after the
  Python wheel and C++ steps). `npm ci` (the committed `package-lock.json`, with every koffi platform package), `npm run typecheck`,
  both packages installed into a new project as a user would (the library must come from the platform package; npm skips the other
  platforms' unpublished optional dependencies), then the tests with the platform package installed into `bindings/node`, `SHARPLIGHT_LIBRARY`
  unset and `SHARPLIGHT_TEST_PLATFORM_PACKAGE=1` (the test "the library comes from the platform package"), with the smoke test's
  SmolLM2-135M-Instruct and whisper-tiny.en on the CPU; on linux-x64 also `bun test`, `deno test --allow-all test/` and `deno check`.
  The platform package goes into the `c-api-<rid>` artifact;
- `tools/publish.sh [--dry-run] VERSION DIR`: jobs `npm` (dry run, every run) and `npm-publish` (release branches) of `c-api.yml`;
  docs/releasing.md "npm".

Version: Nerdbank.GitVersioning's NuGet form (`0.6.0-alpha.639`, `0.6.2`), which is semver as it is; the `version` in the repository's
`package.json` is a placeholder.

Measured on 9031898e6dc8 (EPYC 7543, CPU device, 2026-12-07, Node.js 22.23, Bun 1.4.5, Deno 2.9.8, a local linux-x64 C API package,
after #2118): `tools/ci-test.sh` passes. Node.js: 65 tests pass, 7 skip (no model on that machine). Bun: 63 pass, 7 skip. Deno: 15
tests pass (60 steps), the model-less ones ignored. `deno check` passes.

## Runtimes (#2094)

One package for Node.js, Bun and Deno: there is no runtime switch in the code, except the `#koffi-addon` import below (a package.json
`imports` condition, not a run-time check). All three load koffi's Node-API module (koffi's binaries
come from its `@koromix/koffi-<platform>` optional dependencies, so the install script Bun and Deno skip by default is not needed) and run
the whole test suite. Rules that keep it that way:

- Only `node:` built-ins that Bun and Deno implement (`fs`, `path`, `os`, `process`, `module`); no `require` (except in
  `lib/koffi-addon-bun.js`, which only Bun loads), no Node-only globals.
- JSDoc `import('../index.js')` with the extension: Deno type-checks the JavaScript files of a test run and does not resolve
  extensionless specifiers.
- The library lookup's "next to the executable" uses `process.execPath`: `node` / `bun` / `deno`, or the executable `deno compile`
  made.

| Runtime | Asynchronous calls | Single executable |
| --- | --- | --- |
| Node.js ≥ 20 | libuv's thread pool, 4 threads unless `UV_THREADPOOL_SIZE` | — |
| Bun (1.4.5 checked) | Bun's Node-API work pool | `bun build --compile` works since #2123 (library next to the executable or `SHARPLIGHT_LIBRARY`; below) |
| Deno 2 (2.9.8 checked) | Deno's Node-API work pool | `deno compile` works (library next to the executable or `SHARPLIGHT_LIBRARY`) |

Bun single executables (#2123): koffi 3 loads its `.node` file through `createRequire(import.meta.url)` with a package name computed at
run time (`@koromix/koffi-<os>-<cpu>`), which Bun's bundler cannot follow, so before #2123 the executable failed with "Cannot find the
native Koffi module". Now package.json maps `#koffi-addon` to `lib/koffi-addon-bun.js` under the `bun` condition (`lib/koffi-addon.js`, empty,
for Node.js, Deno and other bundlers); `lib/native.js` imports it before koffi. It requires the `.node` files with literal paths
(`@koromix/koffi-darwin-arm64/darwin_arm64/koffi.node`, ...; on Linux the glibc file, then the musl one), which `bun build --compile`
embeds (it defines `process.platform` / `process.arch` for its `--target`), and answers koffi's own `require('@koromix/koffi-<os>-<cpu>')`
with the embedded file through `Module._resolveFilename`, only when that resolution fails (koffi has no hook for a preloaded addon).
`bun app.js` and `bun test` resolve koffi as before. The requires sit in `try` blocks so a bundle for a platform whose koffi package is not
installed still builds (`bun build --target=bun` resolves every branch): such an executable fails at start with koffi's message, so for a
cross-compile (`--target=bun-linux-x64`, ...) install that platform's koffi package first (`bun install --os=linux --cpu=x64`); with
every platform's package installed, each executable carries all eight `.node` files (~10 MB more). The bundle-only `bun build --target=bun`
emits the addon as an asset beside the script. `test/bun-compile.test.js` compiles `examples/chat.js`, copies the library next to it and runs
it from a temporary folder without `node_modules` (skips without `bun` on PATH or `SHARPLIGHT_TEST_BUN`). Measured on Mac-mini (Apple M6,
Bun 1.4.5, 2026-12-07, SmolLM2-135M Q8_0 on the CPU): the 91 MB executable streams the story and the JSON answer; cross-compiles for
`bun-linux-x64`, `bun-linux-x64-musl`, `bun-linux-arm64`, `bun-windows-x64` and `bun-darwin-x64` build and contain the addons (not run
there).

Deno's permissions: `--allow-ffi --allow-env --allow-read --allow-sys` (`--allow-write` for `writeWav` only); the library itself is not
sandboxed. Measured on Mac-mini (Apple M6, CPU device, 2026-12-07, Qwen3-0.6B Q8_0): with 6 chats running on one model, a further
`engine.devices()` waited 1,313 ms on Node with the default pool and 0-1 ms on Node with `UV_THREADPOOL_SIZE=16`, Bun and Deno; with 24
chats it waited 42 ms on Bun and 1 ms on Deno.

## Development and tests

```sh
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out
export SHARPLIGHT_LIBRARY=$PWD/out
cd bindings/node
npm install
npm test                       # node --test: models SHARPLIGHT_TEST_* in test/library.test.js, default ~/models paths; missing ones skip
npm run typecheck              # strict tsc over test/types/usage.ts against index.d.ts
bun test                       # npm run test:bun: the same node:test files under Bun
deno test --allow-all test/    # npm run test:deno
deno check test/types/usage.ts # npm run typecheck:deno
node examples/chat.js ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf cpu
```

`test/layout.test.js` compiles a C program against `sharplight.h` with `cc` and compares the size and every field offset of each struct
in `STRUCTS` with koffi's layout; after a header change that touches a mirrored struct, update `lib/native.js` until it passes.

The task / session test files (`test/sessions.test.js`, `text-tasks`, `vision`, `generation`, `audio-tasks`; helpers in `test/helpers.js`)
use the Python and Rust tests' models and variables (`SHARPLIGHT_TEST_<NAME>`, also `SHARPLIGHT_SMOKE_<NAME>`): the artifacts
`models/text-task-session-slm-issue-2104.tar.gz`, `models/python-task-models-issue-2046.tar.gz` and `models/vision-slm-issue-2105.tar.gz`
extracted into `~/models`; AUDIO_EMBED / SEPARATION / MUSIC / MESH / OCR / UPSCALE / ENHANCE_MODEL only through the variables (`.slm`:
`sharplight-convert convert <folder> <out.slm>`). Measured on fedora-ws (CPU device, 2026-12-07, Node.js 22.23): 87 of 89 tests pass in
28 s with CLAP, HTDemucs, MusicGen-small, TripoSR and PP-OCRv5 mobile converted from `~/models` (the classifier, upscaling and SeedVR2
tests skip without models).

Measured on fedora-ws (Ryzen 9 7950X, CPU device, 2026-12-07, Node.js 22.23, koffi 3.4.1): 34 of the 35 tests pass in 10 s on a quiet
host (SmolLM2-135M Q8_0 chat / embedding / reranking, whisper-tiny Q8_0 transcribing jfk.wav, pocket-tts speaking); the text
classification test skips without `SHARPLIGHT_TEST_CLASSIFIER_MODEL`.

Measured on Mac-mini (Apple M6, CPU device, 2026-12-07, koffi 3.4.1, Qwen3-0.6B Q8_0 as `SHARPLIGHT_TEST_CHAT_MODEL`, whisper-tiny Q8_0,
pocket-tts): every test but the classifier's (no model) passes on Node.js 22.21 (34 of 35, 3.8 s), Bun 1.4.5 (33 of 34, 4.9 s) and Deno
2.9.8 (all 29 steps but one, 4.5 s); `examples/chat.js` streams and answers with the JSON schema on all three, Deno also without a
`node_modules` folder (`--node-modules-dir=none`) and as a `deno compile` executable.
