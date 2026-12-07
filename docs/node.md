# Node.js

`bindings/node` (#2091) holds the Node.js (server-side JavaScript) bindings of the [C API](c-api.md), the NativeAOT library
`Sharplight.Native`: the npm package `sharplight`, ES modules with TypeScript types, over [koffi](https://koffi.dev) (an FFI with prebuilt
binaries: no compiler and no node-gyp step for users). The package's [README](../bindings/node/README.md) is the user guide (also the npm
page); this page is the maintainer's view.

| File | Contents |
| --- | --- |
| `lib/native.js` | the library lookup and ABI check, the struct layouts (koffi structs named as in `sharplight.h`, `STRUCTS`), the function prototypes, `callSync` / `callAsync`, `read` (fields below `struct_size`), `Arena` (argument memory) |
| `lib/engine.js` | `Engine`: create (storage root, providers, log level, `onLog`, the process-wide settings), devices, select, restart-required, plan-fit, precompile, create / load models, close |
| `lib/model.js` | `Model`: load (progress, `AbortSignal`), unload, info, load statistics, task info, chat / warm-up / stream, the tasks, close |
| `lib/chat.js` | chat requests (messages with text / image / audio parts, replayed tool calls, tools, tool choice, JSON schema / object, thinking, sampling, penalties, logit bias, stop strings, timeout, spoken answers), results, `ChatStream` |
| `lib/tasks.js` | transcription, embeddings, reranking, text classification, speech synthesis |
| `lib/cancel.js` | `AbortSignal` → `sharplight_cancellation` for one call |
| `lib/wav.js` | `readWav`, `parseWav`, `encodeWav`, `writeWav` (Node only) |
| `index.d.ts` | the types (checked by `test/types`, strict `tsc`) |

## Coverage

| Node.js | C API |
| --- | --- |
| `loadLibrary`, `version`, `abiVersion`, `libraryAvailable` | `sharplight_abi_version`, `_version` |
| `Engine.create(options)`, `close()` | `sharplight_engine_create` / `_destroy` |
| `devices`, `selectDevice`, `restartRequired`, `planFit`, `precompile` | `sharplight_engine_get_devices`, `_select_device`, `_get_restart_required`, `_plan_fit`, `_precompile` |
| `createModel` / `loadModel`, `Model.load`, `unload`, `info`, `loadStatistics`, `taskInfo`, `close` | `sharplight_model_*` |
| `Model.chat` (`onText`, `onAudio`), `stream`, `warmUp` | `sharplight_model_chat`, `_warm_up` |
| `transcribe`, `embed`, `rerank`, `classifyText`, `synthesizeSpeech` | `sharplight_model_transcribe`, `_embed`, `_rerank`, `_classify_text`, `_synthesize_speech` |
| `signal` (an `AbortSignal`) on loads, precompile, chat and tasks | `sharplight_cancellation_*` |

Not wrapped yet: live transcription and speech conversations, video chat parts, output allocators, the other text tasks (multi-vector /
sparse embeddings, zero-shot, token classification, entities, span scoring, decisions), time series, audio tasks, vision, image / video /
3D generation (#2118); the package does not bundle the library yet, CI does not run its tests and it is not published (#2119).

## Design

- **koffi, not a node-gyp addon.** koffi ships prebuilt binaries for every platform the C API has (linux / macOS / Windows, x64 / arm64), so
  the package is plain JavaScript and builds nowhere; Python (ctypes) and Rust (libloading) load the library the same way at run time. The
  lookup order equals theirs (`loadLibrary`, `SHARPLIGHT_LIBRARY`, next to the executable / main script, the system's search path); the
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
- **Lifetimes.** `Engine` tracks its models: `engine.close()` destroys them in the library and marks them closed. `close()` twice is a
  no-op; calls on a closed engine or model are `invalid_state`. Both implement `Symbol.asyncDispose`.

## Development and tests

```sh
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out
export SHARPLIGHT_LIBRARY=$PWD/out
cd bindings/node
npm install
npm test                       # node --test: models SHARPLIGHT_TEST_* in test/library.test.js, default ~/models paths; missing ones skip
npm run typecheck              # strict tsc over test/types/usage.ts against index.d.ts
node examples/chat.js ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf cpu
```

`test/layout.test.js` compiles a C program against `sharplight.h` with `cc` and compares the size and every field offset of each struct
in `STRUCTS` with koffi's layout; after a header change that touches a mirrored struct, update `lib/native.js` until it passes.

Measured on fedora-ws (Ryzen 9 7950X, CPU device, 2026-12-07, Node.js 22.23, koffi 3.4.1): 34 of the 35 tests pass in 10 s on a quiet
host (SmolLM2-135M Q8_0 chat / embedding / reranking, whisper-tiny Q8_0 transcribing jfk.wav, pocket-tts speaking); the text
classification test skips without `SHARPLIGHT_TEST_CLASSIFIER_MODEL`.
