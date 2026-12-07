# Node.js, Bun and Deno

`bindings/node` (#2091) holds the server-side JavaScript bindings (Node.js; Bun and Deno since #2094) of the [C API](c-api.md), the NativeAOT library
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

## Runtimes (#2094)

One package for Node.js, Bun and Deno: there is no runtime switch in the code. All three load koffi's Node-API module (koffi's binaries
come from its `@koromix/koffi-<platform>` optional dependencies, so the install script Bun and Deno skip by default is not needed) and run
the whole test suite. Rules that keep it that way:

- Only `node:` built-ins that Bun and Deno implement (`fs`, `path`, `os`, `process`, `module`); no `require`, no Node-only globals.
- JSDoc `import('../index.js')` with the extension: Deno type-checks the JavaScript files of a test run and does not resolve
  extensionless specifiers.
- The library lookup's "next to the executable" uses `process.execPath`: `node` / `bun` / `deno`, or the executable `deno compile`
  made.

| Runtime | Asynchronous calls | Single executable |
| --- | --- | --- |
| Node.js ≥ 20 | libuv's thread pool, 4 threads unless `UV_THREADPOOL_SIZE` | — |
| Bun (1.4.5 checked) | Bun's Node-API work pool | `bun build --compile` does not embed koffi's `.node` (koffi loads it through `createRequire` with a computed name): only with `--external koffi` and koffi in a `node_modules` reachable from the working folder (#2123) |
| Deno 2 (2.9.8 checked) | Deno's Node-API work pool | `deno compile` works (library next to the executable or `SHARPLIGHT_LIBRARY`) |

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

Measured on fedora-ws (Ryzen 9 7950X, CPU device, 2026-12-07, Node.js 22.23, koffi 3.4.1): 34 of the 35 tests pass in 10 s on a quiet
host (SmolLM2-135M Q8_0 chat / embedding / reranking, whisper-tiny Q8_0 transcribing jfk.wav, pocket-tts speaking); the text
classification test skips without `SHARPLIGHT_TEST_CLASSIFIER_MODEL`.

Measured on Mac-mini (Apple M6, CPU device, 2026-12-07, koffi 3.4.1, Qwen3-0.6B Q8_0 as `SHARPLIGHT_TEST_CHAT_MODEL`, whisper-tiny Q8_0,
pocket-tts): every test but the classifier's (no model) passes on Node.js 22.21 (34 of 35, 3.8 s), Bun 1.4.5 (33 of 34, 4.9 s) and Deno
2.9.8 (all 29 steps but one, 4.5 s); `examples/chat.js` streams and answers with the JSON schema on all three, Deno also without a
`node_modules` folder (`--node-modules-dir=none`) and as a `deno compile` executable.
